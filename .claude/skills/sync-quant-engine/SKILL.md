---
name: sync-quant-engine
description: Copy the Model Quantization Optimizer's engine (mqo/) into Model Merger with sync-mqo.mjs and test both apps. Use after a change to mqo/ that Model Merger needs too, such as a new format (w4a8, w6a8, nvfp4), or when asked whether Merger's engine is up to date.
---

# Sync the quantization engine into Model Merger

`apps/rulz-model-merger/engine/mqo` is a copy of `apps/RulZ-Model-Quantization-Optimizer/mqo` without `mqo/app`. Never
edit it by hand: the app and its tests compare every file with the checksums in `engine/MQO_VERSION.json`.
`engine/win/` is Merger's own and is not part of the copy.

## 1. See what differs

From the repository root:

```bash
diff -rq apps/RulZ-Model-Quantization-Optimizer/mqo apps/rulz-model-merger/engine/mqo
grep '"version"' apps/rulz-model-merger/engine/MQO_VERSION.json
```

`Only in apps/RulZ-Model-Quantization-Optimizer/mqo: app` is always there. If that is all, the copy is up to date: stop.
(`__pycache__` lines don't count.) If only asked whether it is up to date, report the differences and stop here.

Read the differences. For each one, decide whether Merger has to change too: its own code starts the engine
(`src/main/quant/`) and repeats some of it in TypeScript (`src/shared/quant*.ts`). A new format needs work there as well;
the copy alone does not offer it to the user.

## 2. Commit the engine change, then copy

The script copies from a commit, not from the working files, so commit the change to `mqo/` first.

```bash
cd apps/rulz-model-merger
node tools/sync-mqo.mjs ../RulZ-Model-Quantization-Optimizer \
  $(git log -1 --format=%H -- ../RulZ-Model-Quantization-Optimizer/mqo)
git status --short engine
```

The manifest records that commit. If the branch is rebased afterwards, run the script again.

Stage by name: `git add apps/rulz-model-merger/engine`.

## 3. Test both apps

These tests are written for Windows; on Linux many of Merger's fail or hang because of Windows paths, without any change.
In a cloud session, compare with the same tests before the sync, and let the pull request's CI (Windows) decide.

```bash
cd apps/rulz-model-merger                              # npm ci first when node_modules is missing
npm run typecheck
npm test

cd ../RulZ-Model-Quantization-Optimizer
export CUDA_VISIBLE_DEVICES=-1                         # PowerShell: $env:CUDA_VISIBLE_DEVICES = '-1'
python -m unittest tests.test_app tests.test_audit_2026_12_28_optim_app
node --test tests/*.test.js
```

CI does not run the engine's own tests (`test_core_*`, `test_depth`, `test_blocks` ...): they need a ComfyUI install. On
the owner's PC run them on the CPU with ComfyUI's Python, `CUDA_VISIBLE_DEVICES` still -1:
`C:\ai\ComfyUI\venv\Scripts\python.exe -m unittest discover -s tests`. If that was not possible, say so.

Real measurements, renders and rentals need the owner's yes first, with the estimated cost and time.

## 4. Ship

A sync changes Model Merger, so it gets a version bump and a wiki entry like any other change (`.claude/ship.json`,
component `model-merger`). Say in the pull request which engine version it went from and to, and what was not tested.
