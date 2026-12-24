# RulZ Image Crawler: plan for features 1 to 9

**Done:** shipped as 1.10.0 to 1.13.0. This is kept as a record of the plan and is no longer updated; test counts were left
out. The [README](../README.md) describes what was built. For example, closing the sign-in window saves nothing until you
press Save, and more than the site's own cookies is kept (also its stored page data and its parent domain's cookies).

The plan was based on `origin/main` at Image Crawler 1.9.0, the tray-icon release.

## Ground rules

- Build in a new worktree cut from `origin/main`.
- Ship in four releases, one PR each, following `.claude/ship.json`: version bumped in the PR in
  `crawler_app/__init__.py`, `crawler_app/pyproject.toml` and `image_detection/pyproject.toml`;
  merge when CI is green; tag `rulz-image-crawler-v<version>`; then add the version to the
  "Recent versions" list on the wiki's `Image-Crawler*.md` pages (CRLF kept, pages staged by name).
- Read the RulZ AI Tools design guide before any UI work and use its tokens for every new control.
- Tests: `python -m pytest crawler_app` and `python -m pytest image_detection`, real Chromium and a
  fake model, no GPU. Every feature adds tests. Any live check on the real model happens only after
  the user says yes to that GPU use.
- `static/index.html` is one file every feature touches: within a phase the back-end work runs in
  parallel and one agent changes the page after.
- New endpoints go behind main's existing origin and host checks; new background work goes through
  main's in-flight byte budget (`CRAWLER_MAX_INFLIGHT_MB`) and duplicate-start guard.
- Old runs (made before these versions) must still open, list and zip as they do now.
- Nothing deletes or overwrites a file the user already has. Where a feature "replaces" something,
  the old file stays and is only marked as replaced.

## Phase A: 1.10.0, small and independent (features 5, 8)

**5. Saved checklists.**
- Save the current description and checklist under a name; a list to pick, rename and delete.
- Stored in `checklists.json` next to the `output` folder (not inside a run), written safely
  (temp file, then replace).
- Picking one fills the description and checklist; generating is skipped.

**8. Link include/exclude patterns.**
- Two boxes under the crawl limits: "Only follow links containing" and "Never follow links
  containing". One pattern per line, plain text with `*` as a wildcard. No regular expressions.
- Applies to links found on pages, never to the start address. Pictures are not filtered.
- Progress shows "links filtered out"; a crawl that reads only the start page says the patterns may
  be too strict.

## Phase B: 1.11.0, several descriptions and near-duplicates (features 1, 3)

Level 3 (it changes what a run and its `matches.json` are; features 2, 4 and 6 build on it): Opus
builds, Codex and Antigravity review, Grok in the background.

**1. Several descriptions in one search.**
- Up to 8 descriptions per search, each with its own checklist and its own "save if confidence".
- Mode: **Any** (kept when at least one description matches) or **All** (kept only when every
  description matches).
- Model calls: **one description per call** (decided from the measurement below). Packing was
  planned, but the live check (2026-12-13, GPU 0, 125 past matches, 6 descriptions, an empty cache
  per pass) showed it changes answers: 38 of 750 flipped, "blonde hair" went from 14 to 29 yes with
  the same pictures also "dark hair" at ~1.00. Packing was only 17% faster (365 s vs 442 s). The
  per-slot context measured 4,096 tokens; 8 checklists of 2,000 characters in one call overflowed it
  (4,247 tokens), one per call always fits.
- Storage (matches.json version 2): each image is saved once; its entry has the result for every
  description (match, confidence, evidence); the run's metadata lists the descriptions and the mode.
  Version 1 files are read as a run with one description.
- Matches page: one chip per description to filter; the confidence slider applies to the chosen
  one. The zip has one subfolder per description (an image matching two appears in both subfolders
  of the zip; on disk it is one file).

**3. Near-duplicate filter** (built on the version 2 format).
- After an image is fetched, a visual fingerprint (a 64-bit perceptual hash made with Pillow only,
  no numpy) is compared with the run's earlier images.
- A copy that looks the same and is the same size or smaller is skipped before the model.
- A copy that looks the same but is larger is judged like any new image, because the model can miss
  small details in a small copy. If it matches, it is saved as a new file; the smaller earlier match
  stays on disk and is marked "replaced by a larger copy" in `matches.json`, and the matches page,
  zip and export show only the larger one.
- Setting: Near-duplicates: Off / Strict (default) / Loose. Counter "near-duplicates skipped".
- Folder scans get it too (the scanned folder is never changed).
- Risk: similar but different photos (a burst of shots) treated as one. Strict by default; tests
  with crops, resizes and re-compressions, and with two different but similar photos.

## Phase C: 1.12.0, review and re-runs (features 2, 6, 7)

**2. Review and teach.**
- Near-misses are kept: images the model said no to, where the chance of yes was still at least 0.2
  (the app's confidence for a "no" is the chance of no, so this is confidence ≤ 0.8). They go to a
  `_review` subfolder of the run. When the run reaches the cap (1,000 images or 2 GB) it
  stops adding near-misses and says so; nothing already saved is deleted. Folder scans store only a
  reference to the original file, not a copy.
- A **Review** tab shows matches and near-misses side by side, each with 👍 / 👎. Marks are saved in
  the run folder (`labels.json`).
- **Suggest a tighter checklist**: the model gets the current checklist and its own evidence text for
  each image you marked wrong, and writes a new checklist. Old and new are shown side by side to edit
  before use. One model call (GPU, a few seconds).
- **Re-check this run** with the new checklist: re-judges the images already on disk (matches and
  near-misses), no re-crawl. Results go to a new run folder; the old run stays as it was. GPU, about
  1 to 2 s per image, less where the cache has them.
- **Export labels** writes the marks in the format `eval_labeled.py` reads.

**6. "Only new images" re-run.**
- Every run (from 1.12.0) saves the picture addresses and content hashes it looked at
  (`seen.json`, compressed).
- Past searches gets **Run again, new images only**: same settings and checklists; pictures seen
  before are skipped before downloading. Results go to a new run folder.
- Runs from before 1.12.0 have no such list: those re-download everything but skip judging what the
  model cache already has. The page says so.

**7. Search queue.**
- **Add to queue** instead of starting: several sites or folders, each with its own settings or all
  with the same checklist. They run one after another, never two at once.
- The queue is saved to disk; after a restart it shows as paused and continues on Resume.
- Queue panel: reorder, remove, pause the queue, skip the current item.

## Phase D: 1.13.0, training export and sign-in (features 4, 9)

**4. Export as a training dataset.**
- From a run (its chosen description and confidence): copy the shown matches to a folder you pick,
  each as the image plus a same-name `.txt`, the layout RulzTrainer and the Training Captioner use.
- Options: trigger word at the start of each caption; minimum resolution (skip smaller); resize the
  long edge; crop to square around the subject: the model is asked for the subject's box (one call
  per image) and the square crop is centred on it, falling back to a centre crop when no box comes
  back. Off by default; the original files are never changed, only the exported copies.
- Captions are written by the crawler's Qwen3-VL during export, with a caption prompt you can edit
  and save. When crop is on, the box and the caption come from one call where they fit. GPU: about
  1 to 2 s per image (more with the crop). The page shows the estimate before you start.
- Never overwrites a file already in the target folder; it refuses and asks for an empty folder.
- Measured 2026-12-14 (Qwen3-VL-8B Q8_0, RTX 5060 Ti, 10 past matches): the subject box comes back in 0-1000 coordinates relative to the picture (a pixel reading was wrong on all 10). Caption and box in one call made captions about 30% shorter (95 vs 140 words), so 1.13.0 asks separately: caption about 4 s on one slot, box 0.55 s.

**9. Sites that need a sign-in.** Level 3 (security): Opus builds, Codex and Antigravity review,
Grok in the background.
- **Sign in to this site** opens a visible Chromium window at the site. You sign in yourself; the app
  never sees or stores your password.
- When you close the window, the app saves the session, keeping only the cookies of that site and
  its subdomains: sign-in through Google or another provider leaves that provider's cookies out.
  Saved to a `sessions\` folder in the app folder, which git ignores and the app never serves,
  zips, logs or exports.
- A crawl of that site uses the session. Pictures are downloaded through the same browser session,
  and the browser only sends a site's cookies to that site.
- The page lists saved sign-ins with **Forget** buttons.
- Limits shown in the UI: some sites ban accounts that crawl; CAPTCHAs and two-step sign-in still
  need you; an expired session needs a new sign-in (the crawl reports "signed out" when pages start
  sending it to a login page).

## Team and order

| Phase | Builders | Reviews |
|---|---|---|
| A (5, 8) | Sonnet: back end for both; then Sonnet for the page | Codex |
| B (1, 3) | Opus: engine split, version 2 format, pipeline, storage; then Opus for the page | Codex + Antigravity, Grok in background |
| C (2, 6, 7) | Sonnet: review and teach; Sonnet: re-runs and queue; then one Sonnet for the page | Codex + Antigravity |
| D (4, 9) | Sonnet: dataset export; Opus: sign-in; then one Sonnet for the page | 4: Codex. 9: Codex + Antigravity, Grok in background |

The Fable advisor reads the phase B design (format version 2) and the feature 9 design before those
are built. The orchestrator checks every result (diff, tests) before merging and asks before any GPU
run.

## Owner's decisions (2026-12-13)

1. Feature 4 captions: the crawler writes them with its own model.
2. Feature 4 crop: around the subject (model-found box), centre crop as fallback.
3. Feature 2 near-miss cap: 1,000 images / 2 GB per run.
4. Order: releases A, B, C, D as above.

## Rough size

About 3,500 to 5,000 lines including tests over the four releases. A is the smallest; B and C the
largest.
