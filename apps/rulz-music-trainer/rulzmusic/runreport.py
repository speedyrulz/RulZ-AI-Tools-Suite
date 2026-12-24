"""Print-friendly reports (a picture and a PDF) made from the files already saved with a run or a race.

Nothing here touches a model or a GPU: it reads config.yaml / run_config.json, status.json, train.log, the probe WAVs
named in status.json, the export files and, when the dataset folder is on this PC, its songs and sidecars.
A missing part is left out, never an error. matplotlib (Agg) is imported only inside the functions that draw.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import textwrap
import time
from pathlib import Path

PALETTE = {"background": "#ffffff", "panel": "#f5f5f7", "raised": "#ebebef",
           "border": "#d9d9de", "strong": "#c4c4cb", "text": "#111114",
           "body": "#2a2a30", "muted": "#5f6068", "faint": "#68696f",
           "accent": "#ed000d", "accent_text": "#c8000b", "ok": "#15803d",
           "warn": "#a16207", "danger": "#d4161c"}

WIDTH = 16.0            # inches; at 100 dpi the picture is 1600 px wide
PDF_HEIGHT = 20.0
MARGIN = 0.7
MAX_PICTURE_RUNS = 6
MAX_PICTURE_ROWS = 12   # score-table rows in the picture; the PDF has every step
MAX_PICTURE_HEIGHT = 200.0  # inches; the largest page a PDF may have
EXPORT_SUFFIXES = (".safetensors", ".pt", ".ckpt", ".bin")
SETTING_SECTIONS = ("model", "train", "samples", "probes")
RUN_COLORS = ("accent", "body", "ok", "warn", "muted", "danger")
RUN_STYLES = ("-", "--", ":", "-.")


# ---------------------------------------------------------------------------------------------------- reading files

def _json(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _config(folder):
    result = _json(folder / "run_config.json")
    if not result:
        try:
            import yaml
            result = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8")) or {}
        except (OSError, ValueError, ImportError, Exception):  # a damaged YAML file is just a missing part
            result = {}
    return result if isinstance(result, dict) else {}


def _inside(folder, name):
    """Only follow paths recorded inside the run, including after resolving links."""
    try:
        path = (folder / str(name)).resolve()
        return path if path.is_relative_to(folder.resolve()) and path.is_file() else None
    except (OSError, ValueError):
        return None


def _runs(folder):
    race_path = next((folder / n for n in ("race.json", "remote_race.json") if (folder / n).is_file()), None)
    if race_path is None:
        return [folder], False
    race = _json(race_path)
    runs = []
    for row in race.get("runs", []):
        name = row.get("name") if isinstance(row, dict) else row
        if isinstance(name, str) and name and Path(name).name == name and name not in (".", ".."):
            beside = folder.parent / name
            runs.append(beside if beside.is_dir() or not (folder / name).is_dir() else folder / name)
    return runs, True


def _numbers(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _fmt(value, spread=None):
    if not _numbers(value):
        return "—"
    result = f"{value:.3f}"
    if _numbers(spread):
        result += f" ± {spread:.3f}"
    return result


def _when(value):
    """A readable local date and time for an epoch number (or the text already there)."""
    if _numbers(value) and value > 0:
        try:
            return time.strftime("%d %b %Y %H:%M", time.localtime(value))
        except (OverflowError, OSError, ValueError):
            return ""
    return str(value) if isinstance(value, str) else ""


def _duration(seconds):
    if not _numbers(seconds) or seconds < 1:
        return ""
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours} h {minutes:02d} min"
    return f"{minutes} min {secs:02d} s" if minutes else f"{secs} s"


def _size(n):
    if n < 1024:
        return f"{n:,} bytes"
    for unit, power in (("KB", 1), ("MB", 2), ("GB", 3)):
        if n < 1024 ** (power + 1) or unit == "GB":
            return f"{n / 1024 ** power:.1f} {unit}"


def _exports(folder, status):
    """Export files at the top of the run folder, plus folders named in status.json's exports."""
    rows = []
    try:
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in EXPORT_SUFFIXES:
                rows.append(f"{p.name} ({_size(p.stat().st_size)})")
    except OSError:
        pass
    exports = status.get("exports")
    for value in (exports.values() if isinstance(exports, dict) else []):
        target = _inside_dir(folder, value)
        if target is not None:
            try:
                total = sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
            except OSError:
                continue
            rows.append(f"{target.name}/ ({_size(total)})")
    return rows


def _inside_dir(folder, name):
    try:
        path = (folder / str(name)).resolve()
        return path if path.is_relative_to(folder.resolve()) and path.is_dir() else None
    except (OSError, ValueError, TypeError):
        return None


def _log_problems(folder):
    try:
        lines = (folder / "train.log").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return [line.rstrip() for line in lines
            if re.search(r"\b(warn(?:ing)?|error|critical|traceback)\b", line, re.I)][-50:]


# ---------------------------------------------------------------------------------------------------- settings

def _flatten(value, prefix=""):
    """(dotted key, value) pairs; lists stay whole."""
    if isinstance(value, dict):
        for key, val in value.items():
            yield from _flatten(val, f"{prefix}.{key}" if prefix else str(key))
    else:
        yield prefix, value


def _show(value):
    text = json.dumps(value, ensure_ascii=False)
    return text.strip('"') if isinstance(value, str) else text


_defaults_cache = {}
# Settings with no fixed family default: the wizard picks them from the dataset size, the GPU or this PC's WebUI
# settings, so a difference from the form is not a real difference. They are listed under "Other settings".
VARIES = {"model.max_seconds", "model.license_accepted", "model.base_precision", "train.steps",
          "train.warmup_steps", "train.save_every", "samples.every"}


def _family_defaults(family, variant_given):
    """The values the Train page / trainer use when nothing is changed, as a flat {key: value} dict, or {} when this
    family has none we can trust. Read from the WebUI's own form defaults and the trainer's family loop defaults."""
    if family in _defaults_cache:
        return _defaults_cache[family]
    result = {}
    if family in ("acestep15", "stableaudio3"):
        try:
            from .runsettings import FAMILY_LOOP_DEFAULTS
            from .webui.runconfig import form_defaults, to_config
            form = {**form_defaults(), "family": family}
            if family == "stableaudio3":
                form["variant"] = None  # the form's "base" is ACE-Step's; to_config then uses the SA3 default
                from .webui.runconfig import recommend  # the wizard's Stable Audio 3 values (rank 16, ...)
                wizard = recommend(None, 3, family="stableaudio3")
                form.update({k: wizard[k] for k in ("adapter", "rank", "alpha", "lr", "lr_scheduler",
                                                    "grad_accum", "caption_dropout")})
            cfg = to_config(form)
            cfg["train"] = {**cfg["train"], **FAMILY_LOOP_DEFAULTS.get(family, {})}
            for section in SETTING_SECTIONS:
                for key, value in _flatten(cfg.get(section) or {}, section):
                    if value is not None and key not in VARIES:  # None means "no value chosen yet", not a default
                        result[key] = value
        except Exception:  # noqa: BLE001  (torch or the WebUI missing: everything is listed under Other settings)
            result = {}
    _defaults_cache[family] = result
    return result


def _same(a, b):
    if _numbers(a) and _numbers(b):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    return a == b


def _settings(config):
    """(different, same, other): different = [(key, value, default)] for settings that differ from the family default,
    same = [(key, value)] equal to it, other = [(key, value)] with no reliable default (names, folders, held-out...)."""
    defaults = _family_defaults(str(config.get("family") or ""), "variant" in (config.get("model") or {}))
    different, same, other = [], [], []
    for key, value in ((k, v) for s in SETTING_SECTIONS for k, v in _flatten(config.get(s) or {}, s)):
        if key in defaults:
            (same if _same(value, defaults[key]) else different).append(
                (key, value) if _same(value, defaults[key]) else (key, value, defaults[key]))
        else:
            other.append((key, value))
    for key in ("name", "dataset", "output_dir", "cache_dir", "resume_from"):
        if config.get(key) not in (None, ""):
            other.append((key, config[key]))
    return different, same, other, bool(defaults)


def _diff_text(different):
    """The changed settings as one text for the picture; a long value is shortened (the PDF's table has it in full)."""
    def short(value):
        text = _show(value)
        return text if len(text) <= 120 else text[:120] + "…"

    return "   ".join(f"{k}: {short(v)} (default {short(d)})" for k, v, d in different)


# ---------------------------------------------------------------------------------------------------- run data

def _score_rows(status):
    return [s for s in status.get("scores", []) if isinstance(s, dict) and _numbers(s.get("step"))]


def _summary_rows(status):
    """Table rows (strings or (string, colour key)) for probe_summary, one per scored step."""
    rows = []
    for row in status.get("probe_summary", []):
        if not isinstance(row, dict):
            continue
        flags = row.get("flagged") or []
        flags = flags if isinstance(flags, list) else [flags]
        rows.append([str(row.get("step", "—")),
                     _fmt(row.get("drift"), row.get("drift_spread")),
                     _fmt(row.get("held_out"), row.get("held_out_spread")),
                     _fmt(row.get("wer_change"), row.get("wer_change_spread")),
                     _fmt(row.get("pq"), row.get("pq_spread")),
                     (", ".join(map(str, flags)), "danger") if flags else ("Clear", "ok")])
    return rows


SUMMARY_COLUMNS = [("Step", .08, "left"), ("Style drift ± spread", .21, "left"),
                   ("Held-out similarity ± spread", .24, "left"), ("WER change", .17, "left"),
                   ("PQ ± spread", .16, "left"), ("Memorization", .14, "left")]


def _finetune(status, config):
    """The lines about a full fine-tune run (status.json's `finetune`, else the config's section), or []."""
    from .status import finetune_lines

    lines = finetune_lines(status.get("finetune"), status.get("step") or 0)
    if not lines:
        section = config.get("finetune") if isinstance(config, dict) else None
        if isinstance(section, dict) and section.get("enabled"):
            ranks = section.get("extract_ranks")
            lines = ["Full fine-tune (no progress was recorded)"
                     + (f"; LoRA ranks {', '.join(map(str, ranks))}" if isinstance(ranks, list) and ranks else "")]
    return lines


def _info(folder, status, config):
    """Everything the picture and the PDF show about one run."""
    model = config.get("model") if isinstance(config.get("model"), dict) else {}
    remote = _json(folder / "remote.json")
    started, ended = status.get("started"), status.get("finished") or status.get("ended")
    if ended is None and status.get("state") in ("done", "stopped", "failed"):
        ended = status.get("updated")
    span = _duration(ended - started) if _numbers(started) and _numbers(ended) else ""
    parts = [str(config.get("family") or ""), str(model.get("variant") or ""), str(model.get("adapter") or ""),
             _when(started), f"took {span}" if span else "",
             f"steps {status['step']} of {status['steps']}" if "step" in status and "steps" in status else "",
             f"state {status['state']}" if status.get("state") else ""]
    if remote.get("instance") is not None:
        parts.append(f"instance {remote['instance']}")
    different, same, other, have_defaults = _settings(config)
    return {"folder": folder, "name": folder.name, "status": status, "config": config,
            "summary": "   ·   ".join(p for p in parts if p),
            "different": different, "same": same, "other": other, "have_defaults": have_defaults,
            "table": _summary_rows(status), "exports": _exports(folder, status),
            "finetune": _finetune(status, config),
            "rights": config.get("rights"), "remote": remote, "problems": None}


def _thumb_rows(info, which):
    """Probe WAV rows to draw: which="ends" = in_style seed 42 at first and last scored step; "last" = every probe of
    the last scored step."""
    folder, status = info["folder"], info["status"]
    rows = [s for s in _score_rows(status) if _inside(folder, s.get("path", ""))]
    if not rows:  # no scores yet: the sample list the trainer writes
        rows = [s for s in status.get("samples", []) if isinstance(s, dict) and _numbers(s.get("step"))
                and _inside(folder, s.get("path", ""))]
        rows = [{**s, "probe": s.get("probe") or s.get("name", ""), "seed": s.get("seed", "")} for s in rows]
    if not rows:
        return []
    if which == "last":
        last = max(s["step"] for s in rows)
        return [s for s in rows if s["step"] == last]
    wanted = [s for s in rows if s.get("probe") == "in_style" and s.get("seed") == 42] \
        or [s for s in rows if s.get("probe") in ("in_style", None)] or rows
    wanted.sort(key=lambda s: s["step"])
    last = next(s for s in wanted if s["step"] == wanted[-1]["step"])  # both ends show the same probe and seed
    wanted = [s for s in wanted if (s.get("probe"), s.get("seed")) == (last.get("probe"), last.get("seed"))]
    return [wanted[0]] if wanted[0]["step"] == wanted[-1]["step"] else [wanted[0], wanted[-1]]


# ---------------------------------------------------------------------------------------------------- drawing

def _font(plt):
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [n for n in ("Segoe UI", "DejaVu Sans") if n in have] or ["DejaVu Sans"]


def _chars(width_in, fs, mono=False):
    return max(20, int(width_in / (fs * (0.0085 if mono else 0.0072))))


def _plot_loss(ax, infos):
    drawn = 0
    for index, info in enumerate(infos):
        pts = [p for p in info["status"].get("losses", []) if isinstance(p, (list, tuple)) and len(p) >= 2
               and _numbers(p[0]) and _numbers(p[1])]
        if not pts:
            continue
        x, y = [p[0] for p in pts], [p[1] for p in pts]
        avg = [sum(y[max(0, i - 19):i + 1]) / min(i + 1, 20) for i in range(len(y))]
        many = len(infos) > 1
        ax.plot(x, y, color=PALETTE["strong"], linewidth=.7, alpha=.8, label=None if many or drawn else "Raw loss")
        ax.plot(x, avg, color=PALETTE[RUN_COLORS[index % 6]] if many else PALETTE["accent"], linewidth=1.6,
                linestyle=RUN_STYLES[index % 4], label=info["name"] if many else "20-point average")
        drawn += 1
    ax.set_facecolor(PALETTE["panel"])
    ax.set_xlabel("Step", color=PALETTE["muted"], fontsize=8)
    ax.set_ylabel("Loss", color=PALETTE["muted"], fontsize=8)
    ax.tick_params(colors=PALETTE["muted"], labelsize=8)
    ax.grid(True, color=PALETTE["border"], linewidth=.5)
    for spine in ax.spines.values():
        spine.set_color(PALETTE["border"])
    if drawn:
        for label in ax.legend(fontsize=8, frameon=False, labelcolor=PALETTE["body"]).get_texts():
            label.set_parse_math(False)
    else:
        ax.text(.5, .5, "No loss values were saved", ha="center", va="center", color=PALETTE["muted"],
                transform=ax.transAxes)
    return drawn


_mel_cache = {}


def _thumb_heading(rows, tail):
    """The section title of the overview's pictures: the probe and the seed when all pictures share them."""
    probes, seeds = {str(r.get("probe") or "") for r in rows}, {str(r.get("seed", "")) for r in rows}
    parts = [*(probes if len(probes) == 1 else ()), *(f"seed {s}" for s in seeds if len(seeds) == 1 and s), tail]
    return f"Spectrograms ({', '.join(p for p in parts if p)})"


def _spectrogram(ax, folder, row, title=None):
    path = _inside(folder, row.get("path", ""))
    ax.set_xticks([])
    ax.set_yticks([])
    try:
        if path is None:
            raise OSError
        import librosa
        import numpy as np
        key = (str(path), path.stat().st_mtime_ns)
        if key not in _mel_cache:  # the page is laid out twice (measure, then draw): decode each file once
            audio, sr = librosa.load(str(path), sr=22050, mono=True)
            _mel_cache[key] = librosa.power_to_db(librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=64),
                                                  ref=np.max)
        ax.imshow(_mel_cache[key], origin="lower", aspect="auto", cmap="magma")
        ax.set_title(title or f"{row.get('probe', '')} · step {row.get('step', '')} · seed {row.get('seed', '')}",
                     fontsize=8, color=PALETTE["muted"], loc="left", parse_math=False)
        for spine in ax.spines.values():
            spine.set_color(PALETTE["border"])
        return True
    except Exception:  # noqa: BLE001  (an unreadable WAV is left out)
        ax.axis("off")
        return False


class _Doc:
    """Top-down layout in inches. Single-page mode (pdf=None) lays everything on one tall figure of height `height`
    and `finish()` returns it; PDF mode starts a new page when the next block does not fit. `figures`, when given a
    list, holds the figures that are still open, for the caller to close when the layout fails."""

    def __init__(self, plt, height, pdf=None, header="", sections=None, figures=None):
        self.plt, self.H, self.pdf, self.header, self.sections = plt, height, pdf, header, sections
        self.figures = [] if figures is None else figures
        self.fig = self.ax = None
        self.y = MARGIN
        self.new_page()

    def new_page(self):
        if self.fig is not None and self.pdf is not None:
            self.pdf.savefig(self.fig)
            self.close()
        self.fig = self.plt.figure(figsize=(WIDTH, self.H), dpi=100, facecolor=PALETTE["background"])
        self.figures.append(self.fig)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, WIDTH)
        self.ax.set_ylim(self.H, 0)
        self.ax.axis("off")
        self.y = MARGIN
        if self.header and self.pdf is not None:
            self.text(MARGIN, self.y - .2, self.header, 9, "muted")
            self.y += .25

    def close(self):
        self.plt.close(self.fig)
        self.figures.remove(self.fig)

    def ensure(self, h):
        if self.pdf is not None and self.y + h > self.H - MARGIN and self.y > MARGIN + .5:
            self.new_page()

    def text(self, x, y, s, fs, color="body", weight="normal", mono=False):
        # parse_math=False: a caption or a log line with two "$" is plain text, not a formula
        self.ax.text(x, y, s, fontsize=fs, color=PALETTE[color], fontweight=weight, va="top", ha="left",
                     family="DejaVu Sans Mono" if mono else None, parse_math=False)

    def gap(self, h=.2):
        self.y += h

    def title(self, s):
        self.ensure(.6)
        self.text(MARGIN, self.y, s, 22, "text", "bold")
        self.y += .55

    def h2(self, s, need=.7):
        self.ensure(need)
        if self.sections is not None:
            self.sections.append(s)
        self.y += .1
        self.text(MARGIN, self.y, s, 13, "text", "bold")
        self.y += .34

    def para(self, s, fs=9.5, color="body", x=None, width=None, mono=False):
        x = MARGIN if x is None else x
        width = (WIDTH - MARGIN - x) if width is None else width
        lines = []
        for part in str(s).split("\n"):
            lines.extend(textwrap.wrap(part, _chars(width, fs, mono), break_long_words=True,
                                       replace_whitespace=True) or [""])
        step = fs / 72 * 1.55
        for line in lines:
            self.ensure(step)
            self.text(x, self.y, line, fs, color, mono=mono)
            self.y += step
        self.y += .04

    def table(self, columns, rows, fs=8.5, x=None, width=None):
        """columns [(header, relative width, align)], rows [[cell or (cell, colour key)]]; cells wrap, nothing is cut."""
        x = MARGIN if x is None else x
        width = (WIDTH - MARGIN - x) if width is None else width
        total = sum(c[1] for c in columns)
        xs, acc = [], 0.0
        for _, rel, _ in columns:
            xs.append(x + width * acc / total + .08)
            acc += rel
        wrap = [max(6, _chars(width * rel / total - .16, fs)) for _, rel, _ in columns]
        step = fs / 72 * 1.5
        # the row lines that fit under the page header and the table header; None: one sheet, as tall as needed
        page_lines = max(1, int((self.H - 2 * MARGIN - .25 - step - .3) / step)) if self.pdf is not None else None

        def header():
            self.ensure(step + .3)
            self.ax.add_patch(self.plt.Rectangle((x, self.y), width, step + .16, facecolor=PALETTE["panel"],
                                                 edgecolor=PALETTE["border"], linewidth=.8))
            for cx, (head, _, _) in zip(xs, columns):
                self.text(cx, self.y + .08, head, fs, "text", "bold")
            self.y += step + .16

        header()
        for row in rows:
            cells = []
            for cell, w in zip(row, wrap):
                s, color = cell if isinstance(cell, tuple) else (cell, "text")
                cells.append((textwrap.wrap(str(s), w, break_long_words=True) or [""], color))
            total_lines = max(len(c[0]) for c in cells)
            for first in range(0, total_lines, page_lines or total_lines):  # a row taller than a page goes on
                part_cells = [(p[first:first + page_lines] if page_lines else p, color) for p, color in cells]
                h = max(len(p) for p, _ in part_cells) * step + .14
                if self.pdf is not None and self.y + h > self.H - MARGIN:
                    self.new_page()
                    header()
                for cx, (parts, color) in zip(xs, part_cells):
                    for i, part in enumerate(parts):
                        self.text(cx, self.y + .07 + i * step, part, fs, color)
                self.y += h
            self.ax.plot([x, x + width], [self.y, self.y], color=PALETTE["border"], linewidth=.6)
        self.y += .15

    def axes(self, x, w, h):
        return self.fig.add_axes([x / WIDTH, 1 - (self.y + h) / self.H, w / WIDTH, h / self.H])

    def chart(self, infos, h=3.2):
        self.ensure(h + .5)
        ax = self.axes(MARGIN + .55, WIDTH - 2 * MARGIN - .55, h - .35)
        _plot_loss(ax, infos)
        self.y += h + .1

    def thumbs(self, items, columns=2, h=1.9, spec_title=None):
        """items [(folder, row)] drawn in a grid; a file that cannot be read leaves an empty cell out."""
        inner = WIDTH - 2 * MARGIN
        gap = .3
        w = (inner - gap * (columns - 1)) / columns
        self.y += .12
        for start in range(0, len(items), columns):
            self.ensure(h + .5)
            for i, (folder, row) in enumerate(items[start:start + columns]):
                ax = self.axes(MARGIN + i * (w + gap), w, h - .1)
                _spectrogram(ax, folder, row, spec_title(folder, row) if spec_title else None)
            self.y += h + .35

    def finish(self):
        if self.pdf is not None:
            self.pdf.savefig(self.fig)
            self.close()
            return None
        return self.fig


def _meta_lines(doc, info, other_note=True):
    """The settings block of the picture: only what differs from the family defaults."""
    config = info["config"]
    if not config:
        return
    if info["different"]:
        doc.para("Settings that differ from the family defaults: " + _diff_text(info["different"]), 9.5)
    elif info["have_defaults"]:
        doc.para("Settings: all match the family defaults.", 9.5, "muted")
    elif other_note:
        doc.para("The family defaults are not known here, so the settings are listed in the PDF.", 9.5, "muted")


def _footer_lines(doc, info):
    if info["finetune"]:
        doc.para(" | ".join(info["finetune"]), 9.5)
    if info["exports"]:
        doc.para("Exports: " + "; ".join(info["exports"]), 9.5)
    rights = info["rights"]
    if isinstance(rights, dict) and any(rights.values()):
        note = "; ".join(f"{k}: {v}" for k, v in rights.items() if v not in (None, ""))
        doc.para("Rights: " + note, 9.5)
    elif rights:
        doc.para(f"Rights: {_show(rights)}", 9.5)


def _overview(plt, height, folder, infos, race, sections=None, figures=None):
    doc = _Doc(plt, height, sections=sections, figures=figures)
    doc.title(f"{'Race' if race else 'Run'} report: {folder.name}")
    if race:
        doc.para(f"{len(infos)} runs, shown side by side. The report does not pick a winner.", 10, "muted")
        inner = WIDTH - 2 * MARGIN
        per_row = min(len(infos), 3) or 1
        width = (inner - .3 * (per_row - 1)) / per_row
        for start in range(0, len(infos), per_row):
            top, bottom = doc.y, doc.y
            for i, info in enumerate(infos[start:start + per_row]):
                doc.y = top
                x = MARGIN + i * (width + .3)
                doc.text(x, doc.y, info["name"], 12, "text", "bold")
                doc.y += .3
                doc.para(info["summary"] or "No status.json", 9, x=x, width=width)
                if info["different"]:
                    doc.para("Differs from defaults: " + _diff_text(info["different"]), 8.5, x=x, width=width)
                elif info["config"] and info["have_defaults"]:
                    doc.para("Settings: all match the family defaults.", 8.5, "muted", x=x, width=width)
                bottom = max(bottom, doc.y)
            doc.y = bottom + .1
    else:
        info = infos[0]
        doc.para(info["summary"] or "No status.json was found.", 10.5)
        _meta_lines(doc, info)
    doc.gap(.1)
    doc.h2("Loss")
    doc.chart(infos)
    if race and len(infos) > MAX_PICTURE_RUNS:
        doc.para(f"Score tables and spectrograms are shown for the first {MAX_PICTURE_RUNS} of {len(infos)} runs; "
                 "the PDF has every run.", 9, "muted")
        infos = infos[:MAX_PICTURE_RUNS]
    for info in infos:
        if not info["table"]:
            continue
        doc.h2(f"Probe scores: {info['name']}" if race else "Probe scores")
        rows = info["table"]
        if len(rows) > MAX_PICTURE_ROWS:
            doc.para(f"The last {MAX_PICTURE_ROWS} of {len(rows)} scored steps. The PDF has all of them.", 9, "muted")
            rows = rows[-MAX_PICTURE_ROWS:]
        doc.table(SUMMARY_COLUMNS, rows)
    thumbs = [(i["folder"], r) for i in infos for r in (_thumb_rows(i, "ends")[-1:] if race else [])] \
        if race else [(infos[0]["folder"], r) for r in _thumb_rows(infos[0], "ends")]
    if thumbs:
        doc.h2(_thumb_heading([r for _, r in thumbs], "last scored step" if race else "log-mel"), 2.6)
        doc.thumbs(thumbs, columns=min(max(len(thumbs), 1), 3 if race else 2),
                   spec_title=(lambda f, r: f"{f.name} · {r.get('probe', '')} · step {r.get('step', '')} · seed {r.get('seed', '')}") if race else None)
    for info in infos:
        if info["exports"] or info["rights"]:
            if race:
                doc.para(info["name"], 9.5, "text")
            _footer_lines(doc, info)
    return doc, doc.y


def _dataset_folder(folder, config):
    """The dataset folder named in the config, only when it is an absolute path on this PC and the run was trained here.
    A remote run's config holds the instance's relative path (datasets/<name>), which says nothing about this PC: it
    is never looked up here, so an unrelated folder of the same name can never get into a report (review 0.9.0)."""
    name = config.get("dataset")
    if not name or not isinstance(name, str) or (folder / "remote.json").exists():
        return None
    given = Path(name)
    if not given.is_absolute():
        return None
    try:
        return given if given.is_dir() else None
    except OSError:
        return None


def _excluded(root, config, status):
    """The dataset's songs the run left out, as its status file recorded them, else its config. Never the ticks of the
    Dataset page: they can have changed since. A run from before 0.29.0 has neither, and used every song."""
    names = next((v for v in (status.get("excluded"), config.get("exclude")) if isinstance(v, list)), [])
    return {rel for rel in names if isinstance(rel, str) and (root / rel).is_file()}


def _read_songs(root):
    """[(relative name, caption, lyrics present)] using the trainer's own sidecar reader when it can be imported."""
    try:
        from .runsettings import read_sidecars, scan_dataset
        songs = []
        for audio in scan_dataset(root):
            try:
                side = read_sidecars(audio)
            except Exception:  # noqa: BLE001
                side = {}
            songs.append((audio.relative_to(root).as_posix(), str(side.get("caption", "")),
                          bool(str(side.get("lyrics", "")).strip())))
        return songs
    except Exception:  # noqa: BLE001  (no torch here: fall back to the plain caption and lyrics files)
        songs = []
        for audio in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in
                            (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus")):
            base = str(audio.with_suffix(""))
            def read(ending):
                try:
                    return Path(base + ending).read_text(encoding="utf-8-sig").strip()
                except OSError:
                    return ""
            songs.append((audio.relative_to(root).as_posix(), read(".caption.txt"),
                          bool(read(".lyrics.txt") or read(".lyrics"))))
        return songs


def _dataset_rows(songs):
    return [[n, (c[:200] + ("…" if len(c) > 200 else "")) or "(no caption)", "yes" if l else "no"]
            for n, c, l in songs]


def _details(plt, pdf, info, sections, figures=None):
    name, status, config = info["name"], info["status"], info["config"]
    doc = _Doc(plt, PDF_HEIGHT, pdf=pdf, header=f"{name} — details", sections=sections, figures=figures)
    doc.title(name)
    if info["summary"]:
        doc.para(info["summary"], 10)

    if info["finetune"]:
        doc.h2("Full fine-tune")
        for line in info["finetune"]:
            doc.para(line, 9.5)
    doc.h2("Settings")
    if not config:
        doc.para("No config.yaml or run_config.json was saved with this run.", 9.5, "muted")
    if info["different"]:
        doc.para("Differ from the family defaults", 10, "text")
        doc.table([("Setting", .4, "left"), ("This run", .3, "left"), ("Default", .3, "left")],
                  [[k, _show(v), _show(d)] for k, v, d in info["different"]])
    if info["same"]:
        doc.para("Same as the family defaults", 10, "text")
        doc.para("   ".join(f"{k}: {_show(v)}" for k, v in info["same"]), 9)
    if info["other"]:
        doc.para("Other settings (no family default known)", 10, "text")
        doc.para("   ".join(f"{k}: {_show(v)}" for k, v in info["other"]), 9)

    scores = sorted(_score_rows(status), key=lambda s: (s["step"], str(s.get("probe", "")), str(s.get("seed", ""))))
    if scores:
        doc.h2("Probe scores, every step, probe and seed")
        rows = []
        for s in scores:
            aes = s.get("aesthetics") if isinstance(s.get("aesthetics"), dict) else {}
            flagged = bool(s.get("flagged"))
            rows.append([str(s["step"]), str(s.get("probe", "")), str(s.get("seed", "")),
                         _fmt(s.get("style_train")), _fmt(s.get("style_held_out")), _fmt(s.get("prompt_match")),
                         _fmt(s.get("melody")), _fmt(s.get("lyrics")), _fmt(s.get("wer")), _fmt(aes.get("PQ")),
                         ("Flagged", "danger") if flagged else ("Clear", "ok")])
        doc.table([("Step", .06, "left"), ("Probe", .13, "left"), ("Seed", .07, "left"), ("Style (train)", .1, "left"),
                   ("Style (held-out)", .12, "left"), ("Prompt match", .1, "left"), ("Melody", .08, "left"),
                   ("Lyrics", .08, "left"), ("WER", .07, "left"), ("PQ", .07, "left"), ("Memorization", .12, "left")],
                  rows, fs=8)
    held = status.get("held_out")
    if isinstance(held, list) and held:
        doc.h2("Held-out songs")
        doc.para(", ".join(map(str, held)), 9.5)

    doc.h2("Dataset")
    root = _dataset_folder(info["folder"], config)
    if root is not None:
        excluded = _excluded(root, config, status)
        songs = [s for s in _read_songs(root) if s[0] not in excluded]
        doc.para(f"{len(songs)} songs in {root}" + (f" ({len(excluded)} excluded)" if excluded else ""), 9.5, "muted")
        if songs:
            doc.table([("Song", .25, "left"), ("Caption (first 200 characters)", .65, "left"), ("Lyrics", .1, "left")],
                      _dataset_rows(songs), fs=8)
    else:
        where = f" ({config['dataset']})" if config.get("dataset") else ""
        who = "remote instance" if info["remote"] else "run"
        doc.para(f"The dataset folder{where} is not on this PC, so its song list and captions are not included "
                 f"(this {who} named it in its config).", 9.5, "muted")

    thumbs = _thumb_rows(info, "last")
    if thumbs:
        doc.h2(f"Spectrograms, last scored step ({thumbs[0]['step']})", 2.8)
        doc.thumbs([(info["folder"], r) for r in thumbs], columns=3, h=2.0)

    problems = _log_problems(info["folder"])
    if problems:
        doc.h2("Last warnings and errors in train.log")
        for line in problems:
            doc.para(line, 7.5, "body", mono=True)
    doc.finish()


# ---------------------------------------------------------------------------------------------------- entry points

def make_report(folder, png=True, pdf=True, sections=None) -> dict:
    """Write the requested formats under <folder>/report/ and return {"png": path, "pdf": path} for those written.
    `sections`, when given a list, receives the title of every section drawn (the tests read it)."""
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
    except ImportError as exc:
        raise RuntimeError("Please install matplotlib to create a run report (pip install matplotlib).") from exc
    _font(plt)
    folder = Path(folder)
    result = {}
    if not png and not pdf:
        return result
    run_folders, race = _runs(folder)
    infos = [_info(p, _json(p / "status.json"), _config(p)) for p in run_folders]
    if not infos:
        infos = [_info(folder, {}, {})]
    out = folder / "report"
    out.mkdir(parents=True, exist_ok=True)
    figures = []  # this report's open figures only: another thread may be drawing its own
    try:
        # Lay the page out once on a tall sheet to measure it, then again on a sheet of exactly that height.
        probe, end = _overview(plt, 80.0, folder, infos, race, figures=figures)
        probe.close()
        height = min(max(end + MARGIN, 6.0), MAX_PICTURE_HEIGHT)
        doc, _ = _overview(plt, height, folder, infos, race, sections=sections, figures=figures)
        fig = doc.finish()
        if png:
            path = out / f"{folder.name}_report.png"
            fig.savefig(path, dpi=100, facecolor=PALETTE["background"])
            result["png"] = str(path)
        if pdf:
            path = out / f"{folder.name}_report.pdf"
            with PdfPages(path) as document:
                document.savefig(fig)
                for info in infos:
                    _details(plt, document, info, sections, figures)
            result["pdf"] = str(path)
    finally:
        for figure in figures:
            plt.close(figure)
        _mel_cache.clear()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Create a report from a music run or race folder.")
    parser.add_argument("folder", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pdf", action="store_true", help="only the PDF")
    group.add_argument("--png", action="store_true", help="only the picture")
    args = parser.parse_args(argv)
    try:
        paths = make_report(args.folder, png=not args.pdf, pdf=not args.png)
    except (RuntimeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    for path in paths.values():
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
