#!/usr/bin/env python3
"""Release tags from version bumps (auto-tag.yml).

For every component in .claude/ship.json whose version lives in files, compares the version before and after a push to
main. When it changed, and every file of that component agrees on the new version, the component's tag
({id}-v{version}, the launcher's v{version}) is listed for the push commit, unless that tag already exists.

  python3 .github/scripts/auto_tag.py BEFORE AFTER            # prints one tag per line
  python3 .github/scripts/auto_tag.py BEFORE AFTER --existing tags.txt

Only reads git; the workflow creates and pushes the tags.
"""
import argparse
import json
import re
import subprocess
import sys

ZERO = '0' * 40


def show(rev: str, path: str) -> str | None:
    r = subprocess.run(['git', 'show', f'{rev}:{path}'], capture_output=True, text=True, encoding='utf-8', errors='replace')
    return r.stdout if r.returncode == 0 else None


def read_version(text: str | None, spec: dict) -> str | None:
    if text is None:
        return None
    if 'json' in spec:
        try:
            value = json.loads(text)
        except ValueError:
            return None
        keys = spec['json'] if isinstance(spec['json'], list) else [spec['json']]
        for k in keys:
            if not isinstance(value, dict) or k not in value:
                return None
            value = value[k]
        return value if isinstance(value, str) else None
    if 'regex' in spec:
        m = re.search(spec['regex'], text, re.MULTILINE)
        return m.group(1) if m else None
    return None


def component_version(rev: str, comp: dict) -> tuple[str | None, bool]:
    """The version at rev and whether every file agrees on it."""
    files = comp.get('version', {}).get('files', [])
    found = [read_version(show(rev, f['path']), f) for f in files]
    if not found or any(v is None for v in found):
        return None, False
    return found[0], len(set(found)) == 1


def tag_of(comp: dict, defaults: dict, version: str) -> str:
    pattern = comp.get('tag', {}).get('pattern') or defaults.get('tag', {}).get('pattern') or '{id}-v{version}'
    return pattern.replace('{id}', comp['id']).replace('{version}', version)


def tags_for(before: str, after: str, ship: dict, existing: set[str]) -> tuple[list[str], list[str]]:
    tags: list[str] = []
    notes: list[str] = []
    for comp in ship.get('components', []):
        if comp.get('version', {}).get('source') != 'files':
            continue
        new, agree = component_version(after, comp)
        old, _ = component_version(before, comp)
        if new is None or new == old:
            continue
        if not agree:
            notes.append(f"{comp['id']}: version files disagree at {after[:7]}, no tag")
            continue
        tag = tag_of(comp, ship, new)
        if tag in existing:
            notes.append(f'{tag} already exists')
            continue
        tags.append(tag)
    return tags, notes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('before')
    ap.add_argument('after')
    ap.add_argument('--ship', default='.claude/ship.json')
    ap.add_argument('--existing', help='a file with one existing tag name per line')
    a = ap.parse_args()
    if a.before == ZERO or not a.before:
        print('No previous commit (a new branch): nothing to compare.', file=sys.stderr)
        return 0
    with open(a.ship, encoding='utf-8') as f:
        ship = json.load(f)
    existing: set[str] = set()
    if a.existing:
        with open(a.existing, encoding='utf-8') as f:
            existing = {line.strip() for line in f if line.strip()}
    tags, notes = tags_for(a.before, a.after, ship, existing)
    for n in notes:
        print(n, file=sys.stderr)
    for t in tags:
        print(t)
    return 0


if __name__ == '__main__':
    sys.exit(main())
