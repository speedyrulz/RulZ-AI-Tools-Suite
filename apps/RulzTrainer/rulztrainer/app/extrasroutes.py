"""The readouts and shortcuts beside Train settings (parity release 4.105.0, slice K; docs/new-ui-contract.md, "Parity
release: Train readouts"): what the classic Train tab prints under a few settings and the buttons it puts beside
them. One read-only route, GET /train/extras, answers from the draft, outside its lock (a copy is read under it). It
changes nothing, keeps no state of the draft and returns no local path (a dataset is counted, never named).

The classic functions do the work, through Hooks.classic (fixed names; none = that part is null): steps_readout,
dataset_counts, aspect_size, clean_share_hint, wizard_recommendations and the preset constants. alpha_lr_note
(config.py) is imported: it never needed the page.

`?parts=steps,alpha,clean,sample,edit` picks the readouts to work out (default: all five); the page asks for the one a
mounted card draws. The presets (what the buttons write) come with every answer, from the classic constants, so a
button and the classic one cannot disagree. Every route is a plain def (the worker pool, never the event loop)."""
from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from types import SimpleNamespace

from fastapi import Request
from starlette.responses import Response

from rulztrainer.config import STILL_FFN_TARGETS, alpha_lr_note

from .answers import JSONResponse
from . import guide as G
from .security import ApiError

PARTS = ("steps", "alpha", "clean", "sample", "edit")
COUNT_TTL = 8.0  # seconds a dataset's picture count is kept (a folder is walked at most this often per path)
MEMO_LIMIT = 16

# what the classic buttons say on hover (webui.py, the clean-end row)
CLEAN_PRESETS = (
    ("slide", "Slide", "CLEAN_SLIDE",
     "Fizgig's MOSS-Image Slide, 60:7:30:8:3: 60% until epoch 7, 30% at epoch 8, then 60% with every 3rd epoch at 30%, "
     "at half the learning rate. Measured on AdamW."),
    ("slide_muon", "Slide Muon", "CLEAN_SLIDE_MUON",
     "Fizgig's Slide for Muon, 11:7:40:8:3: 11% until epoch 7, 40% from epoch 8, every 3rd epoch at 11% at half the "
     "learning rate. Made together with a face boost RulZ AI Trainer does not have; not measured here."),
    ("slide_ft", "Slide FT", "CLEAN_SLIDE_FT",
     "Fizgig's MOSS-Image full fine-tune default, 11:4:30:8:2 (rotations)"),
    ("h3_image_40", "H3 Image 40", "CLEAN_H3_IMAGE",
     "Fizgig's MiniMax-H3-Image presets: 40% of the steps at the model's last noise level (0.232), where skin, eyes and "
     "fine detail are made, and 12% on each of the other five (about 17% each without it). With timestep sampling "
     "reference"),
)
H3_LIKENESS_TIP = ("Fizgig's MiniMax-H3-Image Likeness optimization (9.7.0): 16.67, 75, 33.33, 75, 50, 75% of the steps "
                   "at the model's last noise level for epochs 1 to 6, 75% after; with it Automagic at 2.5e-4 with its "
                   "ceiling at 2.5e-4, 0.25 MP and the reference timesteps. Fizgig reports its best likeness with it on "
                   "three people's sets, with Automagic 4, which RulZ AI Trainer no longer has: this sets Automagic 5, "
                   "its successor. Not measured here yet")
H3_LIKENESS_NOTE = ("Fizgig's MiniMax-H3-Image Likeness optimization: the clean-end schedule, Automagic 5 at 2.5e-4 (also "
                    "its ceiling; Fizgig's recipe has Automagic 4) and 0.25 MP. Fizgig trains 30 epochs (a run peaked around 15): set the steps to fit")
STILL_TIP = (f"Feed-forward only: {', '.join(STILL_FFN_TARGETS)}. Each must be one of the target layers ticked above.")


def text_of(value) -> str:
    return "" if value is None else str(value)


def number(value, default: int = 0) -> int:
    """A whole number from a box's value (a float 4.0 or text "4"), else `default`."""
    try:
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return default


def register(api, ui, *, no_store: dict) -> None:
    hooks = ui.hooks
    counts: dict = {}  # (path, control folder) -> (taken at, (images, captioned))
    memo: OrderedDict = OrderedDict()  # (part, config text) -> answer
    lock = threading.Lock()

    def reply(data, status: int = 200) -> Response:
        return JSONResponse(data, status_code=status, headers=no_store)

    def classic(name: str):
        return hooks.classic(name) if hooks.classic is not None else None

    def remembered(key, work):
        with lock:
            if key in memo:
                memo.move_to_end(key)
                return memo[key]
        got = work()
        with lock:
            memo[key] = got
            while len(memo) > MEMO_LIMIT:
                memo.popitem(last=False)
        return got

    def picture_count(path: str, control_dir: str):
        """(images, captioned) of a dataset folder, or None when it is not a folder; kept for COUNT_TTL seconds."""
        count = classic("dataset_counts")
        if count is None:
            return None
        key = (path, control_dir)
        now = time.monotonic()
        with lock:
            held = counts.get(key)
        if held is not None and now - held[0] < COUNT_TTL:
            return held[1]
        got = count([path], {path: control_dir} if control_dir else None).get(path)
        with lock:
            counts[key] = (now, got)
            if len(counts) > 256:
                counts.clear()
        return got

    def steps_text(values: dict) -> str:
        """The classic readout under Steps, from the ticked datasets' counts ("" until every one is counted)."""
        readout = classic("steps_readout")
        if readout is None:
            return ""
        entries = []
        for row in values.get("datasets") or []:
            if not isinstance(row, dict) or not text_of(row.get("path")).strip():
                continue
            got = picture_count(text_of(row["path"]), text_of(row.get("control_dir")).strip())
            if got is None:  # a ticked dataset that cannot be counted: the readout waits, as on the classic page
                return ""
            entries.append((got[0], row.get("repeats") or 1, row.get("samples") or 0))
        if not entries:
            return ""
        devices = [x for x in text_of(values.get("devices")).split(",") if x.strip()]
        gpus = len(devices) if values.get("multi_gpu") == "data_parallel" else 1
        crops = text_of(values.get("crop_augment") or "none") != "none"
        return readout(values.get("steps"), values.get("batch_size"), values.get("gradient_accumulation"), gpus,
                       entries, crops=crops)

    def alpha_note(cfg):
        """{"text", "warn"} or None: the classic note under Scale LR to alpha = rank."""
        if cfg is None:
            return None
        try:
            recommend = classic("wizard_recommendations") or G.wizard_recommendations
            rec = recommend(cfg, None, [], None).get("learning_rate")
        except Exception:  # noqa: BLE001 - the readout works without a recommendation
            rec = None
        note = alpha_lr_note(cfg, rec[0] if rec else None)
        return None if note is None else {"text": note[0], "warn": bool(note[1])}

    def edit_note(values: dict, family):
        """{"text", "warn"} or None: the classic note under the datasets when a ticked one has a control folder (edit
        training is for FIBO 2.0 only)."""
        note = classic("edit_training_note")
        if note is None or not family:
            return None
        rows = [r for r in values.get("datasets") or [] if isinstance(r, dict)]
        text, warn = note(rows, family)
        return {"text": text, "warn": bool(warn)} if text else None

    def clean_text(cfg) -> str:
        """The classic hint for the config read with the rest of the answer (one revision for every readout)."""
        hint = classic("clean_share_hint")
        if hint is None or cfg is None:
            return ""
        return hint(SimpleNamespace(to_config=lambda: cfg))

    def sample_text(values: dict) -> str:
        """"= 1024 x 1024" and, when the samples are saved smaller, ", saved at 512 x 512" (the classic label)."""
        size = classic("aspect_size")
        if size is None:
            return ""
        try:
            sw, sh = size(values.get("sample_aspect"), values.get("sample_mp"))
            text = f"= {sw} x {sh}"
            n = number(values.get("sample_downscale"), 1)
            if n > 1:
                text += f", saved at {max(1, -(-sw // n))} x {max(1, -(-sh // n))}"
            return text
        except (TypeError, ValueError):
            return ""

    def presets() -> dict:
        clean = []
        for ident, label, name, tip in CLEAN_PRESETS:
            value = classic(name)
            if isinstance(value, str) and value:
                clean.append({"id": ident, "label": label, "value": value, "tip": tip})
        recipe = classic("H3_LIKENESS_RECIPE")
        likeness = None
        if isinstance(recipe, dict) and recipe:
            likeness = {"label": "H3 Image likeness", "tip": H3_LIKENESS_TIP, "note": H3_LIKENESS_NOTE,
                        "family": "minimax_h3_image", "set": recipe}
        return {"clean": clean, "h3_likeness": likeness,
                "still": {"targets": list(STILL_FFN_TARGETS), "tip": STILL_TIP}}

    @api.get("/train/extras")
    def api_train_extras(request: Request) -> Response:
        """The readouts the classic Train tab prints under Steps, Scale LR to alpha = rank, Clean-end share and the sample
        size, plus the presets of its shortcut buttons: {"id", "rev", "family", "steps": text, "alpha": {"text", "warn"}
        | null, "clean": text, "sample": text, "presets": {...}}. Only the readouts asked for in ?parts= are worked out
        (the others are left out)."""
        asked = [p for p in (request.query_params.get("parts") or "").replace(" ", "").split(",") if p]
        unknown = [p for p in asked if p not in PARTS]
        if unknown:
            raise ApiError(400, "bad_request", f"parts is any of: {', '.join(PARTS)}.")
        parts = asked or list(PARTS)
        draft = ui.draft()
        # one snapshot under the draft's lock: the values, the config, the id and the revision all come from the same
        # moment, so no readout describes other settings than its neighbours (the page drops an answer for an old rev)
        with draft.lock:
            whole = draft.whole_state()
            values = whole.get("form") or {}
            out: dict = {"id": draft.id, "rev": draft.rev, "family": None}
            try:
                cfg = draft.config()
            except Exception:  # noqa: BLE001 - a form that does not hold a config now: the readouts that need one say so
                cfg = None
        if cfg is not None:
            try:
                out["family"] = cfg.arch_name()
            except Exception:  # noqa: BLE001
                pass
        if "steps" in parts:
            try:
                out["steps"] = steps_text(values)
            except Exception:  # noqa: BLE001 - a readout never breaks the page
                out["steps"] = ""
        if "alpha" in parts:
            out["alpha"] = alpha_note(cfg)
        if "clean" in parts:
            key = ("clean", repr(cfg) if cfg is not None else "")
            try:
                out["clean"] = remembered(key, lambda: clean_text(cfg)) if cfg is not None else ""
            except Exception:  # noqa: BLE001
                out["clean"] = ""
        if "sample" in parts:
            out["sample"] = sample_text(values)
        if "edit" in parts:
            try:
                out["edit"] = edit_note(values, out["family"])
            except Exception as e:  # noqa: BLE001 - kept apart from the other readouts, and said (not "no control folder")
                logging.getLogger(__name__).warning("the edit-training note could not be worked out: %s: %s",
                                                    type(e).__name__, e)
                out["edit"] = {"error": "The note about control folders could not be worked out."}
        out["presets"] = presets()
        return reply(out)
