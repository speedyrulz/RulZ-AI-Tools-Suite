"""Source packs for the new UI's help writers (phase 7): what the classic app says about each manual section and each
setting, gathered from the repository's own files, so a writer works from the sources and invents nothing.

    python scripts/help_sources.py OUT [--catalogue CSV]

writes, under OUT (a new or empty folder; one an earlier run made is refreshed: only the .md packs it wrote there are
deleted, and a non-empty folder without its marker file is refused):
    sections/<nn>-<slug>.md   one per classic manual heading (webui.HELP: the ## headings and the FIBO ### subsection):
                              its full text and the setting keys it names
    settings/<section>/<key>.md   one per settings_schema.json key: label, hint, place, level, families, the schema's
                              limits and choices, the classic control's code (label, tooltip, hint) quoted with line
                              numbers from webui.py / vastui.py, the Guided text (guide.py) naming it, the catalogue row
                              and its help_source excerpt, the config.py default and comment, and the HELP paragraphs
                              naming it
    index.md                  counts, and the keys with no classic text beyond the schema hint

It reads only repository files (and the phase-0 catalogue, found above this folder when --catalogue is not given),
imports no webui, contacts nothing and writes only under OUT. tests/test_help_content.py reads the classic headings
with classic_sections() from here."""
from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
WEBUI = APP / "webui.py"
VASTUI = APP / "rulztrainer" / "vastui.py"
GUIDE = APP / "rulztrainer" / "app" / "guide.py"
CONFIG = APP / "rulztrainer" / "config.py"
CATALOGUE_REL = Path("_research") / "trainer-ui-phase0" / "settings-catalogue.csv"
EXCERPT_CAP = 30  # lines of one control's code
MAX_EXCERPTS = 6  # control or guide excerpts per key


# ---------------------------------------------------------------- the classic manual

def help_text(webui: Path = WEBUI) -> tuple[str, int]:
    """webui.HELP's text and the line its literal starts on, read with ast (webui is never imported)."""
    tree = ast.parse(webui.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "HELP" for t in node.targets):
            value = ast.literal_eval(node.value)
            if not isinstance(value, str):
                raise ValueError("webui.HELP is not a string")
            return value, node.value.lineno
    raise ValueError("webui.py has no HELP")


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "section"


def classic_sections(webui: Path = WEBUI) -> list[dict]:
    """The classic manual's headings in order: [{"heading", "level" (2 or 3), "parent" (the ## heading of a ###),
    "title" (the name `replaces` uses: "<parent> / <heading>" for a ###), "body" (the text up to the next heading of
    any level), "line" (webui.py line of the heading)}]."""
    text, start = help_text(webui)
    out: list[dict] = []
    parent = ""
    lines = text.split("\n")
    for i, line in enumerate(lines):
        m = re.match(r"^(#{2,3}) (.+?)\s*$", line)
        if m:
            level, heading = len(m.group(1)), m.group(2)
            if level == 2:
                parent = heading
            title = heading if level == 2 else f"{parent} / {heading}"
            # (the literal's first line is the empty one after the opening quotes)
            out.append({"heading": heading, "level": level, "parent": parent if level == 3 else "", "title": title,
                        "body": [], "line": start + i})
        elif out:
            out[-1]["body"].append(line)
    for s in out:
        s["body"] = "\n".join(s["body"]).strip("\n")
    return out


def paragraphs(body: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]


# ---------------------------------------------------------------- what a section names

BACKTICK = re.compile(r"`([^`\n]+)`")
# what tests/test_help_content.py's loss test checks in a classic section, besides its backticked names
UNIT = (r"(?:%|GB|MB|KB|TB|GiB|MiB|ms|s|sec|min|minutes?|hours?|h|seconds?|days?|steps?|px|MP|fps|frames?|x|×|bit|W|"
        r"K|M|B|k|epochs?)")
NUMBER = re.compile(r"(?<![\w.])(?:\$\d[\d,.]*[MKkB]?|\d+(?:[.,]\d+)*(?:\s?-?\s?)" + UNIT + r")(?![\w])")
URL = re.compile(r"https?://[^\s)<>\]`\"']+")


def loss_items(body: str) -> list[str]:
    """What the loss test checks in a classic section: its backticked names, numbers with a unit and addresses (each
    must reach the topics that replace the section, or their `dropped` list)."""
    items = list(dict.fromkeys(BACKTICK.findall(body)))
    items += [n for n in dict.fromkeys(NUMBER.findall(body)) if n not in items]
    items += [u.rstrip(".,;:") for u in dict.fromkeys(URL.findall(body)) if u.rstrip(".,;:") not in items]
    return items


def mentions(text: str, entry: dict) -> bool:
    """Whether a text names a setting: its key in backticks, a key with an underscore as a word, or (labels of 8 or
    more letters) its label."""
    key = entry["key"]
    if f"`{key}`" in text or re.search(rf"`{re.escape(key)}[ =`]", text):
        return True
    if "_" in key and re.search(rf"(?<![\w]){re.escape(key)}(?![\w])", text):
        return True
    label = (entry.get("label") or "").strip()
    return len(label) >= 8 and label.lower() in text.lower()


# ---------------------------------------------------------------- code excerpts

def numbered(lines: list[str], first: int, last: int) -> str:
    """lines[first..last] (0-based, inclusive) with their 1-based line numbers."""
    return "\n".join(f"{n + 1:>6}  {lines[n]}" for n in range(max(first, 0), min(last, len(lines) - 1) + 1))


def statement_end(lines: list[str], i: int) -> int:
    """The last line of the control statement that starts at line i: up to the next line at the same or a smaller
    indent that starts something else (a new w[...] =, a with, a def), capped at EXCERPT_CAP lines."""
    indent = len(lines[i]) - len(lines[i].lstrip())
    j = i + 1
    while j < len(lines) and j - i < EXCERPT_CAP:
        s = lines[j]
        stripped = s.lstrip()
        if stripped and len(s) - len(stripped) <= indent and not stripped.startswith((".", ")", "]", "}")):
            break
        j += 1
    return j - 1


def control_excerpts(form_keys: list[str], files: dict[str, list[str]]) -> list[tuple[str, int, str]]:
    """(file name, line, numbered code) for each `w["<form key>"] = ...` / `extras["<form key>"] = ...` statement."""
    out = []
    for fk in form_keys:
        pat = re.compile(rf'(?:\bw|extras)\["{re.escape(fk)}"\]\s*=(?!=)')
        for name, lines in files.items():
            for i, line in enumerate(lines):
                if pat.search(line):
                    out.append((name, i + 1, numbered(lines, i, statement_end(lines, i))))
    return out[:MAX_EXCERPTS]


def guide_excerpts(key: str, form_keys: list[str], lines: list[str]) -> list[tuple[int, str]]:
    """guide.py's entries whose "key" or "control" is the setting (or one of its controls), quoted."""
    names = {key, *form_keys}
    out = []
    for i, line in enumerate(lines):
        if any(re.search(rf'"(?:key|control)":\s*"{re.escape(n)}"', line) for n in names):
            out.append((i + 1, numbered(lines, max(i - 1, 0), statement_end(lines, i) + 8)))
    return out[:MAX_EXCERPTS]


def config_comment(lines: list[str]) -> dict[str, dict]:
    """{field: {"line", "code"}}: each TrainConfig field's line, the comment lines just above it and the comment lines
    that continue it below, quoted."""
    out: dict[str, dict] = {}
    start = next((i for i, s in enumerate(lines) if s.startswith("class TrainConfig")), None)
    if start is None:
        return out
    for i in range(start + 1, len(lines)):
        s = lines[i]
        if s and not s.startswith((" ", "#")):
            break
        m = re.match(r"^    ([a-z_][a-z0-9_]*)\s*:\s*[^=]+=", s)
        if not m:
            continue
        first = i
        # a comment above starts "# text"; a comment that continues the line above it is "#" and an indent
        while first - 1 > start and re.match(r"^    #( (?!---)\S.*)?$", lines[first - 1]):
            first -= 1
        last = i
        while last + 1 < len(lines) and re.match(r"^\s{4,}#\s{2,}\S", lines[last + 1]):
            last += 1
        out[m.group(1)] = {"line": i + 1, "code": numbered(lines, first, last)}
    return out


def catalogue_rows(path: Path | None) -> dict[str, dict]:
    if path is None or not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as f:  # (a BOM, if a spreadsheet added one, is dropped)
        return {row["key"]: row for row in csv.DictReader(f)}


def find_catalogue() -> Path | None:
    for parent in [APP, *APP.parents]:
        candidate = parent / CATALOGUE_REL
        if candidate.is_file():
            return candidate
    return None


def pointer_excerpt(pointer: str, files: dict[str, list[str]]) -> str:
    """The catalogue's help_source (apps/RulzTrainer/webui.py:20940): six lines either side, quoted. The pointers are
    from 2026-12-07 and may have drifted."""
    m = re.match(r"^(?:apps/RulzTrainer/)?(.+?):(\d+)$", (pointer or "").strip())
    if not m:
        return ""
    lines = files.get(Path(m.group(1)).name)
    if lines is None:
        return ""
    n = int(m.group(2)) - 1
    return numbered(lines, n - 6, n + 6)


# ---------------------------------------------------------------- the packs

def fence(code: str, lang: str = "python") -> str:
    return f"```{lang}\n{code}\n```"


def limits(item: dict, controls: dict) -> list[str]:
    out = [f"- default (TrainConfig): `{json.dumps(item.get('default'), ensure_ascii=False)}`",
           f"- type: `{item.get('type')}`"]
    for fk in item.get("form_keys") or []:
        c = controls.get(fk)
        if c:
            extras = {k: v for k, v in c.items() if k != "label"}
            out.append(f"- control `{fk}` ({c.get('label', '')!s}): `{json.dumps(extras, ensure_ascii=False)}`")
    restricted = item.get("restricted") or {}
    for family, rule in sorted(restricted.items()):
        out.append(f"- {family}: {rule.get('kind')} - {rule.get('reason', '')}"
                   + (f" (only {rule['only']})" if rule.get("only") else "")
                   + (f" (refuses {rule['forbid']})" if rule.get("forbid") else "")
                   + (f" (when {rule['when']})" if rule.get("when") else ""))
    return out


def setting_pack(item: dict, ctx: dict) -> tuple[str, bool]:
    """(the pack's Markdown, whether any classic text beyond the hint was found)."""
    key = item["key"]
    fks = item.get("form_keys") or []
    lines = [f"# `{key}`: {item.get('label', '')}", "",
             f"- label: {item.get('label', '')}", f"- hint: {item.get('hint', '')}",
             f"- section / sub-group: {item.get('section')} / {item.get('subgroup')}",
             f"- level: {item.get('level')}", f"- families (schema family_note): {item.get('family_note')}",
             f"- classic section: {item.get('classic_section')} (advanced only: {item.get('classic_advanced_only')}, "
             f"in Wizard: {item.get('in_wizard')})",
             f"- notes: {item.get('notes', '')}", f"- classic form keys: {', '.join(fks) or '(none: config only)'}",
             "", "## Allowed values and limits", "", *limits(item, ctx["controls"]), ""]
    found = False
    controls = control_excerpts(fks, ctx["code"])
    lines += ["## The classic control (label, tooltip, hint)", ""]
    if controls:
        # (a control with only its label is no explanation: a tooltip or a hint text is)
        found = any(re.search(r"\.tooltip\(|\bhint\b|ui\.label\(", code) for _, _, code in controls)
        for name, line, code in controls:
            lines += [f"{name}:{line}", "", fence(code), ""]
    else:
        lines += ["(no control statement found)", ""]
    guided = guide_excerpts(key, fks, ctx["guide"])
    if guided:
        found = True
        lines += ["## The Guided view's text (rulztrainer/app/guide.py)", ""]
        for line, code in guided:
            lines += [f"guide.py:{line}", "", fence(code), ""]
    row = ctx["catalogue"].get(key)
    lines += ["## Catalogue row (phase 0, 2026-12-07)", ""]
    if row:
        lines += [f"- {k}: {v}" for k, v in row.items()]
        excerpt = pointer_excerpt(row.get("help_source", ""), ctx["code_all"])
        if excerpt:
            lines += ["", f"help_source excerpt ({row.get('help_source')}; may have drifted):", "", fence(excerpt)]
    else:
        lines += ["(no catalogue row)"]
    lines.append("")
    cfg = ctx["config"].get(key)
    lines += ["## config.py (TrainConfig)", ""]
    if cfg:
        lines += [f"config.py:{cfg['line']}", "", fence(cfg["code"]), ""]
        if "#" in cfg["code"]:
            found = True
    else:
        lines += ["(not a TrainConfig field)", ""]
    named = [(s, p) for s in ctx["sections"] for p in paragraphs(s["body"]) if mentions(p, item)]
    lines += ["## Classic manual paragraphs naming it", ""]
    if named:
        found = True
        for s, p in named:
            lines += [f"From \"{s['title']}\" ({s['file']}):", "", "> " + p.replace("\n", "\n> "), ""]
    else:
        lines += ["(none)", ""]
    return "\n".join(lines), found


def section_pack(n: int, s: dict, entries: list[dict]) -> str:
    keys = [e["key"] for e in entries if mentions(s["body"], e)]
    items = loss_items(s["body"])
    return "\n".join([f"# {s['title']}", "", f"- classic heading: `{'#' * s['level']} {s['heading']}` "
                      f"(webui.py:{s['line']})", f"- `replaces` name: {s['title']}",
                      f"- words: {len(s['body'].split())}", "",
                      "## Setting keys it names", "", *(f"- `{k}`" for k in keys), *([] if keys else ["(none)"]), "",
                      "## What the loss test checks (backticked names, numbers with a unit, addresses)", "",
                      "Each must appear in the topics that replace this section, or in their `dropped` list with a "
                      "reason.", "", *(f"- {t!r}" for t in items), *([] if items else ["(none)"]), "",
                      "## Full text", "", s["body"], ""])


MARKER = ".rulz-help-packs"  # in OUT: this script made the folder, and may delete the packs it wrote there


class OutRefused(Exception):
    """OUT holds files this script did not make."""


def prepare(out: Path) -> None:
    """Make OUT ready: a new or empty folder gets the marker; a folder with the marker loses only the packs an earlier
    run wrote there (the .md files of sections/ and settings/<section>/, and index.md; folders left empty are removed).
    A folder that holds anything and has no marker is refused: nothing in it is touched."""
    out = Path(out)
    if out.exists() and not out.is_dir():
        raise OutRefused(f"{out} is not a folder")
    if out.is_dir() and any(out.iterdir()) and not (out / MARKER).is_file():
        raise OutRefused(f"{out} is not empty and was not made by this script (no {MARKER} in it): give an empty or "
                         "new folder")
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).write_text("Source packs written by scripts/help_sources.py; it deletes only its own .md files "
                              "here.\n", encoding="utf-8", newline="\n")
    old = [*(out / "sections").glob("*.md"), *(out / "settings").glob("*/*.md"), out / "index.md"]
    for f in old:
        if f.is_file() and not f.is_symlink():
            f.unlink()
    for folder in [*(out / "settings").glob("*/"), out / "settings", out / "sections"]:
        try:
            folder.rmdir()  # (only when empty)
        except OSError:
            pass
    for sub in ("sections", "settings"):
        (out / sub).mkdir(exist_ok=True)


def build(out: Path, catalogue: Path | None) -> dict:
    sys.path.insert(0, str(APP))
    from rulztrainer.app import schema

    doc = schema.build()
    entries = doc["settings"]
    sections = classic_sections()
    for i, s in enumerate(sections, 1):
        s["file"] = f"{i:02d}-{slug(s['title'])}.md"
    code = {"webui.py": WEBUI.read_text(encoding="utf-8").split("\n")}
    if VASTUI.is_file():
        code["vastui.py"] = VASTUI.read_text(encoding="utf-8").split("\n")
    ctx = {"controls": doc["controls"], "code": code, "code_all": code,
           "guide": GUIDE.read_text(encoding="utf-8").split("\n"),
           "config": config_comment(CONFIG.read_text(encoding="utf-8").split("\n")),
           "catalogue": catalogue_rows(catalogue), "sections": sections}
    prepare(out)
    for i, s in enumerate(sections, 1):
        (out / "sections" / s["file"]).write_text(section_pack(i, s, entries), encoding="utf-8", newline="\n")
    bare: list[str] = []
    per_section: dict[str, int] = {}
    for item in entries:
        text, found = setting_pack(item, ctx)
        folder = out / "settings" / slug(item["section"])
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{item['key']}.md").write_text(text, encoding="utf-8", newline="\n")
        per_section[item["section"]] = per_section.get(item["section"], 0) + 1
        if not found:
            bare.append(item["key"])
    counts = {"sections": len(sections), "settings": len(entries), "per_section": per_section,
              "no_classic_text": len(bare), "catalogue_rows": len(ctx["catalogue"]),
              "catalogue": str(catalogue) if catalogue else None}
    index = ["# Help source packs", "",
             f"- classic manual headings: {len(sections)} ({sum(1 for s in sections if s['level'] == 3)} subsection)",
             f"- schema settings: {len(entries)}", f"- catalogue rows read: {len(ctx['catalogue'])} "
             f"({catalogue or 'catalogue not found'})", "", "## Settings per section (folder)", "",
             *(f"- {k} (`settings/{slug(k)}/`): {v}" for k, v in per_section.items()), "",
             "## Sections", "", *(f"- `sections/{s['file']}`: {s['title']}" for s in sections), "",
             f"## Keys with no classic text beyond the schema hint ({len(bare)})", "",
             "(no control statement, Guided text, config comment or manual paragraph found)", "",
             *(f"- `{k}`" for k in bare), ""]
    (out / "index.md").write_text("\n".join(index), encoding="utf-8", newline="\n")
    return counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path, help="the folder to write the packs to")
    ap.add_argument("--catalogue", type=Path, default=None, help="settings-catalogue.csv (default: found above here)")
    args = ap.parse_args(argv)
    try:
        counts = build(args.out, args.catalogue or find_catalogue())
    except OutRefused as e:
        print(f"Refused: {e}", file=sys.stderr)
        return 2
    print(json.dumps(counts, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
