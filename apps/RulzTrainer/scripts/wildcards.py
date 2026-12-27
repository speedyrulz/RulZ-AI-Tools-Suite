"""Wildcards in the file arguments of scripts/soup.py and scripts/posthoc_ema.py."""
import glob
from pathlib import Path


def expand_wildcards(names) -> list[str]:
    """The names with * and ? replaced by the files they match, sorted: cmd and PowerShell hand the pattern to the
    program as it is, where bash puts in the files. A [ is part of a folder's or file's name, as on Windows. A pattern
    without a match ends the program and is named."""
    out = []
    for name in names:
        if not ("*" in name or "?" in name) or Path(name).is_file():
            out.append(name)
            continue
        found = sorted(glob.glob(name.replace("[", "[[]")))
        if not found:
            raise SystemExit(f"No file matches {name}")
        out += found
    return out
