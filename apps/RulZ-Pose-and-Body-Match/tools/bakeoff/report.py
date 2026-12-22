"""Stage e: results.json, thumbnails and one self-contained report.html (neutral local page)."""

from __future__ import annotations

import hashlib
import html
from pathlib import Path
from typing import Any, Mapping

from PIL import Image

from posematch.imageio import ImageReadError, load_image

from .analyse import write_json_atomic
from .names import file_name

THUMB_SIDE = 256

CSS = """
body { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; color: #000; background: #fff;
       margin: 16px; font-size: 14px; }
h1, h2, h3 { margin: 18px 0 8px; }
table { border-collapse: collapse; margin: 8px 0 16px; }
th, td { border: 1px solid #bbb; padding: 4px 8px; text-align: left; vertical-align: top; }
th { background: #f2f2f2; }
.input { border: 1px solid #bbb; padding: 8px; margin: 16px 0; }
.head { display: flex; gap: 12px; align-items: center; }
.head img { max-width: 128px; max-height: 128px; border: 1px solid #bbb; }
.rowlabel { font-weight: bold; margin: 10px 0 4px; }
.cells { display: flex; flex-wrap: wrap; gap: 6px; }
.cell { width: 132px; border: 2px solid #bbb; padding: 3px; font-size: 12px; word-break: break-all; }
.cell img { width: 100%; height: 120px; object-fit: contain; background: #f6f6f6; display: block; }
.cell.pick { border-color: #1a8a1a; }
.badge { background: #f5a623; color: #000; padding: 0 4px; font-weight: bold; font-size: 11px; }
.warn { color: #cc0000; font-weight: bold; }
.missed { font-size: 12px; margin: 4px 0; }
.pass { font-weight: bold; }
.fail { font-weight: bold; text-decoration: underline; }
.muted { color: #555; }
"""


def thumb_name(path: str) -> str:
    """File name of a thumbnail: a hash of the source path."""
    return hashlib.sha1(path.encode("utf-8")).hexdigest()[:20] + ".jpg"


def make_thumbnail(src: str, dest: Path) -> bool:
    """Write a JPEG thumbnail (longest side 256). Returns False when the image cannot be read."""
    try:
        rgb = load_image(src)
    except ImageReadError:
        return False
    img = Image.fromarray(rgb)
    img.thumbnail((THUMB_SIDE, THUMB_SIDE))
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest, format="JPEG", quality=85)
    return True


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _num(v: float | None, digits: int = 1) -> str:
    return "-" if v is None else f"{v:.{digits}f}"


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    m, s = divmod(int(round(seconds)), 60)
    h, m = divmod(m, 60)
    return f"{h} h {m} min" if h else (f"{m} min {s} s" if m else f"{s} s")


_name = file_name


def _top_paths(results: Mapping[str, Any]) -> list[str]:
    top = int(results["settings"]["top"])
    wanted: dict[str, None] = dict.fromkeys(results["inputs"])
    for eng in results["engines"]:
        for var in eng["variants"]:
            for entry in var["rankings"].values():
                for r in entry["ranked"][:top]:
                    wanted[r["path"]] = None
    return list(wanted)


def _facing_text(entry_facing: Mapping[str, Any] | None) -> str:
    return "" if not entry_facing else str(entry_facing["label"])


def _cell(rank: int, r: Mapping[str, Any], is_pick: bool, thumbs: Mapping[str, str]) -> str:
    img = thumbs.get(r["path"])
    pic = f'<img src="thumbs/{_esc(img)}" alt="">' if img else '<div class="muted">no thumbnail</div>'
    parts = [
        f'<div class="cell{" pick" if is_pick else ""}">{pic}',
        f'<div>{_esc(_name(r["path"]))}</div>',
        f'<div><b>#{rank} {_num(r["total"])}</b></div>',
        f'<div>pose {_num(r["pose"])} / facing {_num(r["facing"])}</div>',
    ]
    if r.get("ref_facing_label"):
        parts.append(f'<div>{_esc(r["ref_facing_label"])}</div>')
    flags = []
    if r["mirrored"]:
        flags.append('<span class="badge">Mirrored</span>')
    flags.append(f'{int(r["limbs_compared"])}/10 limbs')
    if r["facing_uncertain"]:
        flags.append('<span class="warn" title="front/back check failed">&#9888;</span>')
    parts.append("<div>" + " ".join(flags) + "</div></div>")
    return "".join(parts)


def _front_back_text(fb: Mapping[str, Any]) -> str:
    if fb["passed"] is None:
        why = ", ".join(f"{s['input']} ({s['reason']})" for s in fb["skipped"])
        return "not checked" + (f": skipped {why}" if why else "")
    if not fb["passed"]:
        return f"{len(fb['violations'])} violation(s)"
    return "ok" if fb["applicable"] else "no labels"


def _mirrored_text(mp: Mapping[str, Any]) -> str:
    pairs = mp["pairs"]
    ok = sum(1 for p in pairs if p["passed"] is True)
    unchecked = sum(1 for p in pairs if p["passed"] is None)
    text = f"{ok} of {len(pairs)} found"
    return text + (f", {unchecked} not checked (input skipped)" if unchecked else "")


def _load_text(seconds: float | None) -> str:
    return "not loaded this run" if seconds is None else f"{seconds:.2f} s"


def _summary_tables(results: Mapping[str, Any]) -> str:
    rows = []
    for e in results["engines"]:
        c, t = e["counts"], e["timings"]
        source = e.get("boxes_from")
        boxes_text = f"from {source}" if source else "own detector"
        mark = ' <span class="muted">(pose only)</span>' if source else ""
        rows.append(
            "<tr>"
            f"<td>{_esc(e['engine_id'])}</td><td>{_esc(e['device'])}</td><td>{_esc(boxes_text)}</td>"
            f"<td>{c['total']}</td><td>{c['ok']}</td><td>{c['no_person']}</td><td>{c['unreadable']}</td><td>{c['engine_error']}</td>"
            f"<td>{_num(t['median_s'], 3)}{mark}</td><td>{_num(t['mean_s'], 3)}{mark}</td>"
            f"<td>{_num(t['load_mean_s'], 3)}</td>"
            f"<td>{_duration(t['projected_2000_s'])}{mark}</td><td>{_load_text(t['engine_load_s'])}</td><td>{_esc(e['peak_vram'])}</td></tr>"
        )
    out = [
        "<h2>Summary per engine</h2><table><tr><th>Engine</th><th>Device</th><th>Person boxes</th><th>Images</th>"
        "<th>With person</th><th>No person</th><th>Unreadable</th><th>Engine errors</th><th>Analysis median s / image</th>"
        "<th>Analysis mean s / image</th><th>Decoding mean s / image</th>"
        "<th>First analysis of 2,000 images (with decoding)</th><th>Model load</th><th>Peak VRAM</th></tr>",
        *rows, "</table>",
        "<p class=\"muted\">An engine that gets its person boxes from another engine is timed on pose "
        "only: its times do not include person detection.</p>",
        "<h2>Pass bar</h2><table><tr><th>Engine</th><th>Ranking</th><th>Picks (4 of 5 in top)</th>"
        "<th>Front/back</th><th>Mirrored pairs</th><th>Result</th></tr>",
    ]
    for e in results["engines"]:
        for v in e["variants"]:
            pb = v["pass_bar"]
            pk, lb = pb["picks"], pb["labels"]
            pk_t = "not given" if pk is None else f"{pk['passed_inputs']} of {pk['total_inputs']} inputs pass"
            fb_t = "not given" if lb is None else _front_back_text(lb["front_back"])
            mp_t = "not given" if lb is None else _mirrored_text(lb["mirrored"])
            res = pb["passed"]
            res_t = "not checked" if res is None else ('<span class="pass">PASS</span>' if res else '<span class="fail">FAIL</span>')
            out.append(
                f"<tr><td>{_esc(e['engine_id'])}</td><td>{_esc(v['label'])}</td><td>{_esc(pk_t)}</td>"
                f"<td>{_esc(fb_t)}</td><td>{_esc(mp_t)}</td><td>{res_t}</td></tr>"
            )
    out.append("</table>")
    for e in results["engines"]:
        if e.get("front_back_check_skipped", False):
            out.append(
                f"<p class=\"muted\">{_esc(e['engine_id'])}: Front/back check: not run. This engine gives "
                "no per-joint confidence, so none of its results can carry the warning mark.</p>"
            )
    out.append(
        "<h2>Bone lengths</h2><p class=\"muted\">Left/right ratios should be near 1. Arm length over "
        "shoulder width should stay about the same however people are turned; a wide spread points to "
        "a wrong depth scale.</p><table><tr><th>Engine</th><th>People</th>"
        "<th>Upper arm L/R median</th><th>outside 0.8-1.25</th><th>Thigh L/R median</th>"
        "<th>outside 0.8-1.25</th><th>Arm / shoulder width p5</th><th>p50</th><th>p95</th></tr>"
    )
    for e in results["engines"]:
        b = e["bone_lengths"]
        arm, thigh, aw = b["upper_arm_lr_ratio"], b["thigh_lr_ratio"], b["upper_arm_over_shoulder_width"]
        share = lambda s: "-" if s["share_outside"] is None else f"{100 * s['share_outside']:.0f}%"  # noqa: E731
        out.append(
            f"<tr><td>{_esc(e['engine_id'])}</td><td>{b['people']}</td>"
            f"<td>{_num(arm['median'], 3)}</td><td>{share(arm)}</td>"
            f"<td>{_num(thigh['median'], 3)}</td><td>{share(thigh)}</td>"
            f"<td>{_num(aw['p5'], 3)}</td><td>{_num(aw['p50'], 3)}</td><td>{_num(aw['p95'], 3)}</td></tr>"
        )
    out.append("</table>")
    out.append(_bone_table_section(results))
    return "".join(out)


def _bone_table_section(results: Mapping[str, Any]) -> str:
    out = []
    for e in results["engines"]:
        stats = e.get("bone_table")
        if not stats:
            continue
        if not out:
            out.append(
                "<h2>Bone lengths against the engine's own table</h2><p class=\"muted\">A median "
                "near 1 means the table value fits this engine; a median that is consistently above "
                "or below 1 means the table value should be changed; a wide spread between the 5 % "
                "and 95 % values points to noisy depth.</p>"
            )
        out.append(
            f"<h3>{_esc(e['engine_id'])}</h3><table><tr><th>Bone</th><th>People</th>"
            "<th>Median</th><th>5 %</th><th>95 %</th></tr>"
        )
        for name, b in stats.items():
            out.append(
                f"<tr><td>{_esc(name)}</td><td>{b['n']}</td><td>{_num(b['median'], 3)}</td>"
                f"<td>{_num(b['p5'], 3)}</td><td>{_num(b['p95'], 3)}</td></tr>"
            )
        out.append("</table>")
    return "".join(out)


def _missed_line(var: Mapping[str, Any], in_name: str) -> str:
    picks = var["pass_bar"]["picks"]
    if picks is None or in_name not in picks["inputs"]:
        return ""
    info = picks["inputs"][in_name]
    if not info["picks"]:
        return '<div class="missed">No picks given for this input.</div>'
    if not info["missed"]:
        return f'<div class="missed">All {info["picks"]} picks in the top {picks["top"]}.</div>'
    bits = []
    for m in info["missed"]:
        where = f"rank {m['rank']}" if m["rank"] is not None else str(m["group"])
        bits.append(f"{_esc(m['reference'])} ({_esc(where)})")
    return (f'<div class="missed">{info["in_top"]} of {info["picks"]} picks in the top '
            f'{picks["top"]}. Missed: {", ".join(bits)}</div>')


def _input_sections(results: Mapping[str, Any], thumbs: Mapping[str, str]) -> str:
    top = int(results["settings"]["top"])
    picks_by_name: Mapping[str, list[str]] = results.get("picks") or {}
    out = ["<h2>Inputs</h2>"]
    for in_path in results["inputs"]:
        in_name = _name(in_path)
        img = thumbs.get(in_path)
        pic = f'<img src="thumbs/{_esc(img)}" alt="">' if img else ""
        first = results["engines"][0]["variants"][0]["rankings"][in_path] if results["engines"] else None
        label = _facing_text(first["query_facing"]) if first else ""
        skipped = first["skipped"] if first else None
        out.append(f'<div class="input"><div class="head">{pic}<div><h3>{_esc(in_name)}</h3>')
        out.append(f'<div class="muted">{_esc(label)}</div>' if label else "")
        out.append(f'<div class="warn">Skipped: {_esc(skipped)}</div>' if skipped else "")
        out.append("</div></div>")
        pick_set = set(picks_by_name.get(in_name, []))
        for e in results["engines"]:
            for v in e["variants"]:
                entry = v["rankings"][in_path]
                out.append(f'<div class="rowlabel">{_esc(e["engine_id"])} - {_esc(v["label"])}</div>')
                out.append('<div class="cells">')
                for i, r in enumerate(entry["ranked"][:top], start=1):
                    out.append(_cell(i, r, _name(r["path"]) in pick_set, thumbs))
                out.append("</div>")
                out.append(_missed_line(v, in_name))
        out.append("</div>")
    return "".join(out)


def write_report(out_dir: str | Path, results: Mapping[str, Any]) -> dict[str, Path]:
    """Write results.json, thumbs/ and report.html under `out_dir`. Returns the paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    thumbs: dict[str, str] = {}
    for src in _top_paths(results):
        name = thumb_name(src)
        if make_thumbnail(src, out / "thumbs" / name):
            thumbs[src] = name
    write_json_atomic(out / "results.json", results)
    doc = [
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">',
        "<title>Pose bake-off report</title>",
        f"<style>{CSS}</style></head><body>",
        "<h1>Pose engine bake-off</h1>",
        f'<p class="muted">Top {int(results["settings"]["top"])} references per input. Green outline: '
        "your pick. Generated locally; no network is used.</p>",
        _summary_tables(results),
        _input_sections(results, thumbs),
        "</body></html>",
    ]
    report = out / "report.html"
    report.write_text("".join(doc), encoding="utf-8")
    return {"report": report, "results": out / "results.json", "thumbs": out / "thumbs"}
