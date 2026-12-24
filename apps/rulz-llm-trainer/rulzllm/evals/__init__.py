"""Evaluation of a run beyond its held-out loss (M4 contract 2): probes (rulzllm.evals.probes: fixed prompts answered
by the model at checkpoints) and preference accuracy (rulzllm.evals.preference: chosen against rejected answers of
held-out pairs). The Evaluator here ties them to one model; the trainer uses it between steps and the helper process
(rulzllm.helper) uses it on the second card.

    ev = Evaluator(cfg, job, model=m, info=info, lora=lora, tokenizer=tok, device=dev, max_tokens=16384)
    notes = ev.prepare()                       # reads and renders the probes and pairs (ProbeFileError / PairsError)
    ev.run_probes(0)                           # what the run started from: probes/step-0.jsonl
    ev.run_preference(0)                       # preference/step-0.json
    ev.run_probes(step); ev.run_preference(step)       # a checkpoint's LoRA, which the caller loaded
    scan(job)                                  # status.json's `probes`, `preference`, from the files on disk

Step 0 is the base model (the LoRA switched off) or, for a run that continues from an earlier one (start.run), that
run's adapter, which the caller has loaded (rulzllm.starting.apply).

The files on disk are the truth (a step's file is written whole, so it is either there or not): scan() derives the status
fields from them, so the trainer's status.json, a resume and the helper's own helper.json always agree. Every run_*
call leaves the run as it found it: the model's train / eval flag, the LoRA's scale, the random generators (their
state is saved and put back around the call, as the fit check does) and, on a failure, nothing half written. Running a
step again that is already done does nothing (the file is the record), so a resume or a checkpoint saved twice never
repeats work.

A probes file or pairs file that changed since the run's earlier answers (checked by sha256 against
`probes/manifest.json` / `preference/manifest.json`) moves the earlier folder aside (`probes-before-<time>`) and
starts a fresh one: answers to different prompts never sit in one chart.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Callable

from . import preference, probes
from .preference import PairsError
from .probes import ProbeFileError

__all__ = ["Evaluator", "EvalStop", "PairsError", "ProbeFileError", "preserve_rng", "scan", "clear_outputs",
           "check_files",
           "probes", "preference"]

log = logging.getLogger("rulzllm")
MANIFEST = "manifest.json"


class EvalStop(Exception):
    """Raised by a should_stop callback (the helper's parent is gone): the step under way is abandoned."""


@contextlib.contextmanager
def preserve_rng():
    """Every random generator (python, numpy, torch CPU and CUDA) is put back to where it was when the block began."""
    from rulzllm import checkpoint as ckptio

    snap = ckptio.rng_state()
    try:
        yield
    finally:
        ckptio.set_rng_state(snap)


def _write_json(path: Path, data) -> None:
    from rulzllm.common.atomic import writing

    path.parent.mkdir(parents=True, exist_ok=True)
    with writing(path) as tmp:
        Path(tmp).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def check_files(cfg) -> None:
    """Refuse (ProbeFileError / PairsError) a run whose eval.probes or eval.pairs names a file that is not there, before
    anything in the job dir changes. What is inside them is checked when the evaluator prepares them."""
    ev = cfg.eval
    if ev.probes and not Path(ev.probes).is_file():
        raise ProbeFileError(f"eval.probes: {ev.probes} is not a file")
    for p in ev.pairs:
        if not Path(p).is_file():
            raise PairsError(f"eval.pairs: {p} is not a file")


def clear_outputs(job) -> None:
    """A fresh run's start: the earlier evaluation files of this job dir (probes, preference, helper.json and its stop
    request) go. Never called for a resume."""
    job = Path(job)
    for name in (probes.PROBES_DIR, preference.PREF_DIR):
        shutil.rmtree(job / name, ignore_errors=True)
    for name in ("helper.json", "HELPER_STOP"):
        with contextlib.suppress(OSError):
            (job / name).unlink()


def _manifest_ok(folder: Path, want: dict) -> bool:
    """Whether `folder` holds answers to what `want` describes (or nothing yet). Different: the folder moves aside."""
    if not folder.is_dir() or not any(folder.iterdir()):
        return True
    try:
        have = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(have, dict):
        return False
    # a data fingerprint of None (no run split to take it from) is "unknown" on either side, not a difference
    unknown = {"data_fingerprint"} if have.get("data_fingerprint") is None or want.get("data_fingerprint") is None \
        else set()
    return {k: v for k, v in have.items() if k not in unknown} == {k: v for k, v in want.items() if k not in unknown}


def _fresh_folder(folder: Path, want: dict) -> None:
    if not _manifest_ok(folder, want):
        stamp = time.strftime('%Y%m%d-%H%M%S')
        aside = folder.with_name(f"{folder.name}-before-{stamp}")
        n = 1
        while aside.exists():  # a second move in the same second
            n += 1
            aside = folder.with_name(f"{folder.name}-before-{stamp}-{n}")
        log.warning("%s: its answers are to other prompts than the ones now configured; moved to %s", folder.name,
                    aside.name)
        folder.rename(aside)
    if not (folder / MANIFEST).is_file():
        _write_json(folder / MANIFEST, want)


# ------------------------------------------------------------------------------------------------ status from files
_SCAN_CACHE: dict = {}


def _signature(job: Path) -> tuple:
    sig = []
    for name in (probes.PROBES_DIR, preference.PREF_DIR):
        d = job / name
        try:
            sig.append(tuple(sorted((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in d.iterdir())))
        except OSError:
            sig.append(())
    return tuple(sig)


def scan(job) -> dict:
    """The status fields the files give: `probes` ({done_steps, last_step, count, seconds, refused} or None),
    `preference` ([[step, accuracy, margin, n]]) and `preference_per_token` ([[step, accuracy, margin]] per token).
    Cached while the folders do not change."""
    job = Path(job)
    sig = _signature(job)
    hit = _SCAN_CACHE.get(str(job))
    if hit is not None and hit[0] == sig:
        return json.loads(json.dumps(hit[1]))
    main, per_token = preference.preference_status(job)
    out = {"probes": probes.probes_status(job), "preference": main, "preference_per_token": per_token}
    _SCAN_CACHE[str(job)] = (sig, out)
    return json.loads(json.dumps(out))


# ------------------------------------------------------------------------------------------------ the evaluator
class Evaluator:
    """The probes and pairs of one run on one model (module docstring). `model`, `info`, `lora` (its LoraSet),
    `tokenizer` and `device` (the card the model's embedding is on) are the ones the evaluation runs through;
    `max_tokens` is data.max_tokens. `should_stop` (the helper: raises EvalStop when its parent is gone) is called at
    every probe, token and pair; `on_oom` frees what an evaluation pass that ran out of memory held (its own tensors and the allocator's cache:
    never the training's gradients or optimizer)."""

    def __init__(self, cfg, job, *, model, info, lora, tokenizer, device, max_tokens: int,
                 should_stop: Callable[[], None] | None = None, on_oom: Callable[[], None] | None = None, build=None,
                 batch_pairs: bool | None = None):
        self.cfg, self.job = cfg, Path(job)
        # a pair's chosen and rejected answers as one batch of two (preference.logprob_pair); None: on, unless the
        # environment variable RULZLLM_EVAL_BATCH_PAIRS is 0 / false / off / no
        if batch_pairs is None:
            batch_pairs = os.environ.get("RULZLLM_EVAL_BATCH_PAIRS", "1").strip().lower() not in (
                "0", "false", "off", "no")
        self.batch_pairs = bool(batch_pairs)
        self.build = build  # the run's DatasetBuild: which requests it trains on (the pairs to score depend on it)
        self.errors: list[str] = []  # what prepare() had to leave out
        self.model, self.info, self.lora, self.tokenizer, self.device = model, info, lora, tokenizer, device
        self.max_tokens = int(max_tokens)
        self.should_stop, self.on_oom = should_stop, on_oom
        self.probes: list[probes.Probe] = []
        self.pairs: list[preference.Encoded] = []
        self.probe_info: dict | None = None
        self.pair_info: dict | None = None
        self.stop = set()

    def release(self) -> None:
        """Let go of the model, the LoRA and the dataset, which this object would otherwise keep in memory through the
        run's export. Its status fields still work; it evaluates nothing more."""
        self.model = self.lora = self.build = self.on_oom = None
        self.pairs = []

    @property
    def has_probes(self) -> bool:
        return bool(self.probes)

    @property
    def has_pairs(self) -> bool:
        return bool(self.pairs)

    # ---- setup
    def prepare(self) -> list[str]:
        """Read and render the configured probes and pairs. Never raises for what is wrong with them: probes and pairs are
        prepared on their own, and a part that cannot be used (a probes file with no usable probe, a pairs file that cannot
        be read, a folder that cannot be made) is left out, its reason put in `self.errors` and in the notes, and the other
        part goes on. Returns notes for the log (what was refused, how many pairs are scored)."""
        ev, notes = self.cfg.eval, []
        self.errors = []
        try:
            self.stop = probes.stop_ids(self.tokenizer, self.model)
            if ev.probes:
                self._guard("probes", notes, lambda: self._prepare_probes(notes))
            if ev.pairs:
                self._guard("pairs", notes, lambda: self._prepare_pairs(notes))
        except Exception as e:  # noqa: BLE001  (evaluation must never end a run)
            self.errors.append(f"evaluation setup: {type(e).__name__}: {e}"[:300])
        return notes

    def _guard(self, what: str, notes: list[str], fn: Callable) -> None:
        try:
            fn()
        except Exception as e:  # noqa: BLE001  (this part is left out, the other one goes on)
            if what == "probes":
                self.probes, self.probe_info = [], None
            else:
                self.pairs, self.pair_info = [], None
            msg = f"{what} left out: {type(e).__name__}: {e}"[:300]
            self.errors.append(msg)
            notes.append(msg)
            log.warning("Evaluation setup: %s", msg, exc_info=not isinstance(e, (ProbeFileError, PairsError)))

    def _prepare_probes(self, notes: list[str]) -> None:
        ev = self.cfg.eval
        self.probes, self.probe_info = probes.load_probes(ev.probes, self.tokenizer, max_tokens=self.max_tokens,
                                                          default_new=int(ev.max_new_tokens))
        _fresh_folder(probes.probes_dir(self.job), {
            "probes_sha256": preference.sha256_files([ev.probes]), "max_new_tokens": int(ev.max_new_tokens),
            "prompts": probes.PROMPTS_FILE})
        probes.write_prompts(self.job, self.probes)  # the answers' prompts travel with them (a rental's folder is copied)
        info = self.probe_info
        notes.append(f"probes: {len(self.probes)} from {ev.probes}" + (
            f" (refused rows: {json.dumps(info['refused'])})" if info["refused"] else "") + (
            f"; {info['long']} too long for data.max_tokens {self.max_tokens}: never run" if info["long"] else ""))

    def _prepare_pairs(self, notes: list[str]) -> None:
        """The pairs to score: for every file, the pairs whose request the run did not train on (preference
        .split_by_training against the run's own split). A file beside a data source needs that split (`build`); without
        it none of its pairs are scored (never a guess)."""
        ev = self.cfg.eval
        all_rows, refused, held, files = [], Counter(), [], []
        totals = {"trained": 0, "held_out": 0, "unmatched": 0}
        eval_only_all = True
        for path in ev.pairs:
            pairs, ref = preference.read_pairs(path)
            only = preference.evaluation_only(path, self.cfg)
            if self.build is not None:
                used, counts = preference.split_by_training(pairs, self.cfg, self.build)
            elif only and not self.cfg.start.run:  # (what the earlier run trained can be in any file)
                used, counts = list(pairs), {"trained": 0, "held_out": 0, "unmatched": len(pairs)}
            else:
                used, counts = [], {"trained": 0, "held_out": 0, "unmatched": 0}
                why = "an earlier run may have trained on it" if only else "it is beside a training source"
                notes.append(f"pairs: {path}: {why} and the run's data split is not available: none of it is scored")
            files.append({"file": str(path), "pairs": len(pairs), "scored": len(used), "evaluation_only": only,
                          **counts})
            for k, v in counts.items():
                totals[k] += v
            all_rows += pairs
            held += used
            refused.update(ref)
            eval_only_all = eval_only_all and only
        enc, ref2 = preference.encode_pairs(self.tokenizer, held, max_tokens=self.max_tokens)
        refused.update(ref2)
        self.pairs = enc
        self.pair_info = {"files": files, "read": len(all_rows), "held_out": totals["held_out"],
                          "unmatched": totals["unmatched"], "trained_left_out": totals["trained"], "scored": len(enc),
                          "refused": dict(refused), "evaluation_only": eval_only_all}
        fp = getattr(self.build, "fingerprint", None) if self.build is not None else None
        _fresh_folder(preference.pref_dir(self.job), {"pairs_sha256": preference.sha256_files(ev.pairs),
                                                      "data_fingerprint": fp})
        earlier = getattr(self.build, "history", None)
        label = (f"{totals['held_out']} held-out requests, {totals['unmatched']} evaluation-only, "
                 f"{totals['trained']} left out because the run trains on them"
                 + (" or an earlier run did" if self.cfg.start.run else ""))
        if enc and earlier is not None and earlier.unknown:
            notes.append("pairs: what the earlier runs trained is not fully known, so some of them may have been "
                         "trained before and the accuracy can look better than it is")
        if not enc:
            notes.append(f"pairs: none to score (read {len(all_rows)}; {label}"
                         + (f"; refused {json.dumps(dict(refused))}" if refused else "") + ")")
        else:
            notes.append(f"pairs: {len(enc)} scored of {len(all_rows)} read ({label})"
                         + (f"; refused {json.dumps(dict(refused))}" if refused else ""))

    # ---- one step
    def probes_done(self, step: int) -> bool:
        return probes.step_path(self.job, step).is_file()

    def preference_done(self, step: int) -> bool:
        return preference.step_path(self.job, step).is_file()

    def run_probes(self, step: int) -> dict | None:
        """Answer the probes for `step` (0 = what the run started from: the base, LoRA off, or with start.run the LoRA
        as it is loaded now, like any other step). None when there are no probes or the step is already done."""
        if not self.has_probes or self.probes_done(step):
            return None
        with preserve_rng():
            res = probes.answer_probes(self.model, self.tokenizer, self.probes, step=step, device=self.device,
                                       stop=self.stop, out_dir=probes.probes_dir(self.job), lora=self.lora,
                                       lora_on=step > 0 or bool(self.cfg.start.run), should_stop=self.should_stop,
                                       on_oom=self.on_oom)
        log.info("Probes at step %d: %d answered in %.1f s%s%s", step, res["count"], res["seconds"],
                 f", {res['refused']} not run (too long)" if res["refused"] else "",
                 f", {res['oom']} out of memory" if res["oom"] else "")
        return res

    def run_preference(self, step: int) -> dict | None:
        """Score the held-out pairs for `step` (0 as in run_probes). None when there are no pairs or the step is
        done."""
        if not self.has_pairs or self.preference_done(step):
            return None
        with preserve_rng():
            res = preference.score_pairs(self.model, self.info, self.pairs, self.device, step=step, lora=self.lora,
                                         lora_on=step > 0 or bool(self.cfg.start.run),
                                         should_stop=self.should_stop, on_oom=self.on_oom,
                                         loss=str(self.cfg.memory.loss), chunk=int(self.cfg.memory.ce_chunk),
                                         batch=self.batch_pairs)
        if res["n"] == 0:  # every pair ran out of memory: nothing to record
            log.warning("Preference accuracy at step %d: no pair could be scored (%d out of memory)", step,
                        res["errors"])
            return res
        preference.write_step(self.job, res)
        log.info("Preference accuracy at step %d: %.1f%% of %d pairs, margin %.3f (%.1f s)", step,
                 100 * res["accuracy"], res["n"], res["margin"], res["seconds"])
        return res

    # ---- status
    def status_fields(self) -> dict:
        """status.json's evaluation fields: scan()'s, plus `preference_info` (what the pairs were) and `probe_info`."""
        out = scan(self.job)
        if self.pair_info is not None:
            out["preference_info"] = self.pair_info
        if self.probe_info is not None:
            out["probe_info"] = self.probe_info
        return out
