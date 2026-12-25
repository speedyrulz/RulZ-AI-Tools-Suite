"""The Space overview (0.6.0): where the disk space goes. Pure functions over the records Library._assemble() builds
and the holding entries held() lists: no disk access, no index writes.

Every real file is counted once, by one representative row: a link (symlink, junction) to another indexed file adds no
bytes, and two links to one file are one file (the same rule as totals() and duplicates()); D:\\x seen from WSL as
/mnt/d/x is that one file too (the record's 'real_id'). Hard links are separate real
paths and count as copies: a known limit. A file is in one source, one kind and one base model, so the entries of one
list never overlap and add up to the total."""
from __future__ import annotations

BIGGEST = 20  # the biggest real files listed
DUPLICATE_TOP = 10  # the duplicate groups listed (most wasted space first)


def _size(rec: dict) -> int:
    return int(rec.get('size') or 0)


def real_id(rec: dict) -> tuple:
    """What is the same for every row of one real file."""
    return rec.get('real_id') or (rec.get('side'), rec.get('real_path'))


def representatives(records: list[dict]) -> list[dict]:
    """One row for each real file (real_id): a row that is not a link when there is one (else the first link
    row), ties by key. A link to another indexed file is only a second name of that file."""
    best: dict[tuple, dict] = {}
    for r in records:
        real = real_id(r)
        cur = best.get(real)
        if cur is None:
            best[real] = r
            continue
        mine = (1 if r.get('is_link') else 0, str(r.get('key')))
        theirs = (1 if cur.get('is_link') else 0, str(cur.get('key')))
        if mine < theirs:
            best[real] = r
    return sorted(best.values(), key=lambda r: str(r.get('key')))


def _group(reps: list[dict], name_of) -> dict:
    out: dict = {}
    for r in reps:
        k = name_of(r)
        e = out.setdefault(k, {'files': 0, 'bytes': 0})
        e['files'] += 1
        e['bytes'] += _size(r)
    return out


def emptiable(entry: dict) -> bool:
    """Empty all removes this entry (the Holding tab's rule: not a damaged entry, not one without a journal, not one in
    a holding folder that is not private). An entry that does not say follows its state."""
    flag = entry.get('emptiable')
    return bool(flag) if flag is not None else entry.get('state') not in ('damaged', 'orphan')


def not_checked(entry: dict) -> bool:
    """0.9.0: a Keep one copy entry whose kept copy was never confirmed after the move. Empty all leaves it out (the
    Holding tab's empty_all_size and this module use this one rule)."""
    return bool(entry.get('check_pending'))


def holding_total(entries: list[dict] | None) -> dict:
    """Exactly what Empty all would remove: the entries it takes and their size. not_checked / not_checked_bytes:
    the entries it leaves out because their kept copy was never confirmed (0.9.0 round 4). repairs / repairs_bytes
    (only when there are any): the damaged files of repairs, which it leaves out too (0.17.0)."""
    able = [e for e in (entries or []) if emptiable(e)]
    take = [e for e in able if not not_checked(e)]
    kept = [e for e in able if not_checked(e) and e.get('reason') == 'repair']
    left = [e for e in able if not_checked(e) and e.get('reason') != 'repair']
    return {'bytes': sum(int(e.get('size') or 0) for e in take), 'entries': len(take),
            'not_checked': len(left), 'not_checked_bytes': sum(int(e.get('size') or 0) for e in left),
            **({'repairs': len(kept), 'repairs_bytes': sum(int(e.get('size') or 0) for e in kept)} if kept else {})}


def space(records: list[dict], held: list[dict] | None = None) -> dict:
    reps = representatives(records)
    total = {'files': len(reps), 'bytes': sum(_size(r) for r in reps)}

    sources = {}
    for r in reps:
        rid = r.get('root_id')
        e = sources.setdefault(rid, {'root_id': rid, 'label': r.get('root_label') or '', 'side': r.get('side'),
                                     'files': 0, 'bytes': 0})
        e['files'] += 1
        e['bytes'] += _size(r)
    by_source = sorted(sources.values(), key=lambda e: (-e['bytes'], str(e['label']).lower(), str(e['root_id'])))

    kinds = _group(reps, lambda r: r.get('kind') or 'other')
    by_kind = sorted(({'kind': k, **v} for k, v in kinds.items()), key=lambda e: (-e['bytes'], e['kind']))
    bases = _group(reps, lambda r: r.get('base_model') or '')
    by_base = sorted(({'base_model': k, **v} for k, v in bases.items()),
                     key=lambda e: (-e['bytes'], e['base_model']))

    big = sorted(reps, key=lambda r: (-_size(r), str(r.get('key'))))[:BIGGEST]
    biggest = [{'key': r['key'], 'name': r.get('name') or '', 'side': r.get('side'), 'path': r.get('path') or '',
                'kind': r.get('kind') or 'other', 'size': _size(r)} for r in big]

    # duplicates: the same rule as Library.duplicates(): hashed files with one SHA-256 in two or more real files
    by_sha: dict[str, list[dict]] = {}
    for r in records:
        if r.get('sha256') and r.get('hash_state') == 'done':
            by_sha.setdefault(r['sha256'], []).append(r)
    groups, kept = [], 0
    for sha, members in by_sha.items():
        real = {real_id(m) for m in members}
        if len(real) < 2:
            continue
        if members[0].get('kept_copies'):  # kept on purpose: not waste, but still in the total
            kept += 1
            continue
        size = _size(members[0])
        groups.append({'sha256': sha, 'name': members[0].get('name') or '', 'count': len(real),
                       'wasted': size * (len(real) - 1)})
    groups.sort(key=lambda g: (-g['wasted'], g['sha256']))
    duplicates = {'bytes': sum(g['wasted'] for g in groups), 'groups': len(groups), 'top': groups[:DUPLICATE_TOP],
                  'kept': kept}

    return {'total': total, 'by_source': by_source, 'by_kind': by_kind, 'by_base': by_base, 'biggest': biggest,
            'duplicates': duplicates, 'holding': holding_total(held)}
