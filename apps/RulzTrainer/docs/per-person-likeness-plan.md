# Per-person likeness checks for LoRA Isolation (plan)

Status: built since (`rulztrainer/personlikeness.py`, the setting `likeness_per_person`,
`tests/test_person_likeness.py`). The rest of this file is the plan as written on 2026-12-02. Reviewed by
the Fable advisor (principal engineer); its seven fixes are folded in.

## Goal

A LoRA Isolation run with two or more **people** gets one likeness check per person: its own face and body
references, its own face and body probe prompts, its own 0-100 scale (own step-0 floor, own reference ceiling), its
own smoothed score history and its own best checkpoint. A cross-check scores each person's probe renders against the
other people's references (bleed), shown and logged only.

Today there is one run-wide check: one `face_refs` / `body_refs` pool, one `probe_face_prompt` / `probe_body_prompt`,
one `LikenessController`. `FaceScorer.score` takes the best match over every reference, so with two people's photos in
the pool a render of A that looks like B still scores well, and the scale's ceiling is a mix of both.

## Owner decisions (2026-12-02)

1. The run-wide number (best checkpoint, early stop, lr control, resolution step-up, Keel lookahead, Fleet ranking) is
   the **weakest person's** smoothed combined score.
2. Each person also gets `<job>_best_<person>.safetensors` (e.g. `_best_gweltman`), next to the run's `_best`, when
   `likeness_track_best` is on.
3. Bleed (A's renders scored against B's faces) is **shown and logged only**; it decides nothing.
4. Refused in a multi-person run for now: identity loss, identity alignment (not yet checked for several people),
   reward stage, self-training.
5. Likeness curriculum **follows the weakest person's** face-vs-body gap (the `identity` preset turns it on).
6. v1 limits accepted: second-GPU probes, remote render of probes, in-process races, soup, noise check, block audit
   and the anchored body score do not work in a multi-person run (start error, or probes rendered locally with a log
   line). Fleet races on vast.ai still work: each instance is its own run.
7. Extra prompt-check prompts (`probe_checks`) render **for each person**.

## What a person is

A person = one distinct fused word among the Isolation subjects of kind `person`. Several datasets can share a
trigger (a face set and a body set of one person): they are one person. Things and styles are never checked. The
person key in filenames and records is the fused word, sanitized for file names; every `_best*` filename parser
(resume reconciliation near `trainer.py:3414`, run report, Fleet) and the `history.py` image-name parser must accept
it.

## When it switches on

New setting `likeness_per_person: auto | off` (default auto). Auto = on when `isolation` is on, there are two or more
people, and probes are on (`probe_every > 0` with face and/or body refs). One person (with or without a style or a
thing) = the old single check. `off` keeps today's single mixed check (for comparing).

The mode is stored in the training state. A resumed run keeps the mode it started with, so old runs resume unchanged.

## Who each reference belongs to

No new reference lists. The existing `face_refs` / `body_refs` (files or folders, as ticked in the dataset browser)
are split by which person's dataset folder holds them. A reference outside every person's folders, or a person left
with no face reference and no body reference, is a start error that names the person and says what to tick.

## Each person's probe prompts

`DatasetSpec` gets two optional fields, `probe_face_prompt` and `probe_body_prompt` (empty = derived). Datasets of one
person must not set different ones (start error). Derived: the run's probe prompt is first fused with the rules of the
person it names (as today, `iso.fuse`), then that person's fused word is swapped for this person's fused word.

Working on the fused form keeps the class right ("gweltman" -> "fyxowoman", never "a man" left in a woman's prompt).
If the run's prompt names no person and this person has no own prompt, start error.

## How the scores are kept (the core)

- **Scorers**: one model per scorer kind, as today. Each person gets a shallow copy of the face scorer and of the body
  scorer with `set_references(that person's refs)`, so the InsightFace / AdaFace / DINOv2 / SAM models load once.
  - Checks for the builder: each body scorer class's `set_references` must rebind its reference attributes, never
    mutate a container shared with the original; the buffalo_l face scorer is also the dataset face detector (identity
    comparison at `trainer.py:1920`), and nothing may free its model while the copies use it; `_controller_ceilings`
    and `_setup_gold` run per person.
  - In per-person mode the base `self.face_scorer.score()` / body `score()` must fail loudly, so a call site that was
    not converted cannot silently score against the mixed pool.
- **One `LikenessController` per person**, built from that person's config view (`dataclasses.replace` of the run
  config; `__post_init__` does not validate) with that person's probe prompts, `probe_subject` and `probe_checks`, and
  the run-wide actions turned off: `likeness_patience 0`, `resolution_step_up False`, `likeness_lr_control False`,
  `likeness_curriculum False`, `id_loss_weight 0`.
  - Each keeps its own floors, ceilings, EMAs, gold, framing baseline and prompt-check baseline. Its `save_best` /
    `save_best_face` / `save_best_body` actions save that person's checkpoints; every other action it returns is
    ignored.
- **One aggregate `LikenessController`** that makes the run's decisions, built from a config view with
  `likeness_normalize False`, `probe_ema 0`, `likeness_framing False`, `likeness_track_best_face False`,
  `likeness_track_best_body False` (its face and body bests would jump whenever the weakest person changes; the
  per-person files cover them).
  - After every probe round it is fed the **weakest person's** (lowest per-person `combined_ema`) already-smoothed,
    already-normalized ArcFace face and body, and that person's gold as `seeds["gold"]` when it has gold.
  - Its `combined_ema` therefore equals the weakest person's combined score, and the existing code runs best,
    patience, lr control (on ArcFace, as today), curriculum (the weakest person's gap), step-up and Keel lookahead on
    it.
  - `likeness_best_min_kept`: the aggregate update is told to hold a new best when any person's prompt check is under
    the limit (a small optional `hold` argument on `update`). On step-up every person controller enters the same
    stage.
- The trainer's `self.controller` stays the aggregate, so every existing reader of it (actions, status, Fleet ranking,
  Keel lookahead) keeps working; person controllers live in `self.person_likeness = {person: ...}` and are saved in the
  training state next to the aggregate's.

## Probe round

`_probe_jobs` builds the face and body jobs (and the `probe_checks` jobs) per person, the same seeds for every person,
each job tagged with its person. Images: `probes/stepNNNNNN_<person>_face_K.png` (race prefix in front as today).
`_score_probe` scores each render with its own person's scorers, then with every other person's face scorer for bleed.
Step 0 renders `probe_floor_seeds` per person, as today per run.

Cost: probe time grows with the number of people (two people: about twice the probe renders and scoring).

## Records and status (backward compatible)

`likeness.jsonl` keeps **one row per probe**.

Its flat fields are the weakest person's measured fields (raw and normalized scores, per-seed lists, `scale`) with the
run's decision fields (best, best_step, since_improve, combined_ema, lr_factor, face_bias, stage) from the aggregate
controller, so readers that branch on `scale` or the seed lists (`history.py:202`, `runstats.py:127`,
`likeness_export.py:78`, `runreport.py:371`, `webui.py:1790`) still see a normal normalized row.

Added: `people: {person: <that person's full record>}`, `weakest: <person>` and
`bleed: {"A>B": {"raw": pct, "step0": pct}}`. Rows without `people` are old single-person rows. `status["likeness"]`
gets a `people` map in the same way. Every reader Codex listed (run report, history, web UI, Fleet, runstats, export,
`loratest` scale pick, `rulz_agent`) is checked against a two-person row in tests.

## Refused in per-person mode (v1), each with a clear start error

`id_loss_weight > 0`, `id_align`, `reward_steps > 0`, `selftrain`, `soup_files`, `noise_files`,
`block_audit_every > 0`, `probe_async`, `body_score anchored`, in-process races. Remote render: probes render locally
in this mode (logged once); samples are unaffected. Sample scoring: a sample is scored against the person whose fused
word its prompt names; with none or several it stays unscored.

## Web UI

- Datasets table: two optional prompt fields per person when isolation is on (placeholders show the derived prompt).
- Monitor likeness graph: one line per person plus the run's (weakest) line; bleed as a small table per probe.
- Run report: a per-person section (scores, best step, best file) and the bleed table.
- Follows the RulZ AI Tools design guide (tokens and components read fresh before the UI build).

## Build order and owners

1. Core (Opus, level 3): config field and validation, persons and reference split, prompt derivation, scorer copies,
   person and aggregate controllers, probe jobs and scoring, per-person best saves, resume state, records, refusals.
   Unit tests for each, CPU only (`CUDA_VISIBLE_DEVICES=-1`).
2. After 1 is checked, in parallel: web UI (Sonnet), run report + history + exports readers (Sonnet), README and docs
   (Antigravity).
3. Reviews: Codex and Antigravity (two providers); Grok in the background if it has balance.
4. Live test on a vast.ai instance with a two-person dataset (owner picks the dataset and approves the rental).
5. Ship per `.claude/ship.json`: version bump, PR, CI, merge, tag, wiki.

## Not in v1

Splitting identity loss, identity alignment, reward and self-training per person; bleed acting on the best checkpoint;
per-person async and remote probes; in-process races; soup, noise check and block audit per person; the anchored body
score per person.
