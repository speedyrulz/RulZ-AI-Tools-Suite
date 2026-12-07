"""One-time import of the phase 0 settings catalogue (a CSV, one row per TrainConfig field) into
rulztrainer/app/settings_schema.json.

It was run once, on 2026-12-07, to create the JSON. From now on rulztrainer/app/settings_schema.json is edited by hand
(a new TrainConfig field gets its entry there: tests/test_settings_schema.py fails until it has one). Running this
script again overwrites those edits; it refuses to unless --force is given.

    python scripts/import_settings_catalogue.py settings-catalogue.csv [--out PATH] [--force]

Not stored: the default (read from TrainConfig() when the list is loaded) and the per-family availability (computed from
rulztrainer/capabilities.py). The CSV's help_source column (a webui.py line number) is dropped: it goes stale."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "rulztrainer" / "app" / "settings_schema.json"
# the two sections that have no number in the catalogue come after section 8
UNNUMBERED = {"Tool (not a setting)": 9, "Summary panel": 10}


def split_section(text: str) -> tuple[int, str]:
    head, _, rest = text.partition(" ")
    if head.isdigit():
        return int(head), rest
    return UNNUMBERED[text], text


def convert(rows: list[dict]) -> list[dict]:
    seen: dict[tuple, int] = {}
    out = []
    for row in rows:
        number, name = split_section(row["new_section"].strip())
        order = seen.get((number, name), 0) + 1
        seen[(number, name)] = order
        out.append({
            "key": row["key"].strip(),
            "type": row["type"].strip(),
            "level": row["level"].strip(),
            "section": name,
            "section_order": number,
            "subgroup": row["new_subgroup"].strip(),
            "order": order,
            "label": row["classic_label"].strip(),
            "hint": row["hint"].strip(),
            "classic_section": row["classic_section"].strip(),
            "classic_advanced_only": row["classic_advanced_only"].strip() == "yes",
            "in_wizard": row["in_wizard"].strip() == "yes",
            "family_note": row["families"].strip(),
            "notes": row["notes"].strip(),
        })
    return out


def write(path: Path, settings: list[dict]) -> None:
    """One entry per line, so a hand edit or a review diff stays small. LF line endings."""
    lines = ",\n".join("    " + json.dumps(s, ensure_ascii=False) for s in settings)
    text = '{\n  "version": 1,\n  "settings": [\n' + lines + "\n  ]\n}\n"
    path.write_bytes(text.encode("utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--force", action="store_true", help="overwrite an existing settings_schema.json")
    args = ap.parse_args(argv)
    if args.out.exists() and not args.force:
        print(f"{args.out} exists and is edited by hand now; pass --force to overwrite it.", file=sys.stderr)
        return 1
    with open(args.csv, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    settings = convert(rows)
    write(args.out, settings)
    print(f"{len(settings)} settings written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
