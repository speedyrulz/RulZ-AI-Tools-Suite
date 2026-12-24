# Plan: memory estimates that learn from benchmarks

Status: built in 0.45.0 (2026-12-01). Reviewed by the advisor (Fable) before building; the build was reviewed by Grok
and seven findings were fixed (two disagreeing samples no longer cancel out, per-GPU outliers trimmed per GPU, an
unknown llama.cpp build uses the newest build's samples, 'partial' follows the calibrated total, the corrected note
names the prompt length). Runs saved before 0.45.0 count too: they have no model file size, and the model id, from its
path, still matches.

Later versions added cases; the code is `src/shared/calibration.ts`:

- **Never calibrated:** a load with the automatic GPU cache (`moeCache`), and one that fills one GPU first (split mode
  `fill`). Their size follows the memory that is free, so the raw estimate is shown.
- **Correction pool:** measurements made with an older, less exact estimate are left out: from before 0.88.3 for hybrid
  models and models with tensor placement rules, and from before 0.95.1 for models with a per-layer embedding table.
- **Per result:** a benchmark that varied the llama.cpp build keeps the build of each result.

## Goal

The load-settings benchmark measures each combination's peak VRAM (nvidia-smi, minus the use before the load) and keeps
it in `benchmarks.json` next to the estimate made just before that load. Today that measurement only appears in the
results table: `estimateMemory()` (`src/main/models/estimate.ts`) is a pure calculation from the GGUF, the load
settings and free memory, so the load screen keeps showing the same number however far off benchmarks showed it to be.

After this change the estimate shown for a local model uses those measurements.

## What the saved benchmarks show (read 2026-11-30)

Three runs, all Inkling-2-Mini IQ3_S, single GPU, 64K context, 2K prompt, llama.cpp build 12827:

| Combination | Estimate | Peak | Peak − estimate | Peak / estimate |
| --- | --- | --- | --- | --- |
| KV f16 | 21,252 MiB | 14,280 | −6,972 | 0.672 |
| KV bf16 | 21,252 | 14,030 | −7,222 | 0.660 |
| KV q8_0 | 20,180 | 13,031 | −7,149 | 0.646 |
| KV q5_1 | 19,822 | 12,742 | −7,080 | 0.643 |
| KV q5_0 | 19,751 | 12,718 | −7,033 | 0.644 |
| GPU layers auto | 20,180 | 13,038 | −7,142 | 0.646 |

- The estimate is about 7 GB (a third) too high for this model on every setting. The second run skipped all eight
  combinations as "likely out of memory", although the first run had loaded five of them.
- The difference stays within 250 MiB across KV types, while the ratio drifts from 0.643 to 0.672. **A fixed offset
  describes the error better than a ratio**, as expected: the formula parts (weights, KV cache) are right, and the
  error sits in the constants and buffers (600 MiB per GPU, 3 % of the file, Inkling's scratch buffer, compute buffers).
- With a single-GPU split the unused GPU still shows 75 to 297 MiB of "use" (other programs). Only GPUs the estimate
  places the model on count.

## Decisions (owner, 2026-11-30)

| Question | Decision |
| --- | --- |
| How the load screen uses measurements | **Both**: settings that were benchmarked exactly show the measured VRAM; other settings show an estimate corrected by this model's benchmark error, with a note saying what it rests on |
| Verdict (fits / partial / likely OOM, and the benchmark's *skip likely OOM*) | **Both directions**: the corrected or measured number drives the verdict, also when it is lower than the plain estimate |
| Where measurements come from | **Benchmarks only**; normal loads are not measured |
| vast.ai rentals | **This PC only**; rental estimates (`remote:estimate`) are unchanged |

## Design

### 1. Raw and calibrated estimates (main process)

- `estimateMemory()` stays as it is: the *raw* estimate. A benchmark still stores the raw estimate as
  `result.estimate`, so the error is always measured against the uncorrected calculation and corrections never feed
  on themselves.
- New pure module `src/shared/calibration.ts`:
  `calibrate(raw: MemoryEstimate, cfg: LoadConfig, model: ModelEntry, samples: VramSample[], gpus: GpuFree[]): MemoryEstimate`.
  It returns a copy with `gpuBytes`, `perGpu[].bytes` and `verdict` replaced, plus a new optional `calibration`
  field (section 5). Verdict rules are the same as in `estimateMemory`: every GPU within 95 % of its free memory,
  `partial` when `gpuLayers` is auto and it fits together with RAM, the RAM check for CPU-held experts unchanged.
  No usable sample: the raw estimate comes back unchanged, with no note.
- `src/main/index.ts`: `estimate()`, used by `models:estimate`, loading (each instance's stored estimate) and the
  benchmark, becomes `calibrate(rawEstimate(...), ...)` for local models. `rawEstimate()` stays for what the benchmark
  stores.
- Benchmark runner (`src/main/bench/runner.ts`): `deps.estimate` splits into `rawEstimate` (stored on the result) and
  `estimate` (calibrated; its verdict decides *skip likely OOM*). Results earlier in the same run count for the
  combinations after them.
- Samples are kept indexed in memory by model id and rebuilt when the bench store changes. `models:estimate` runs on
  every settings change and must not re-read the file.

### 2. Samples

A benchmark result is a sample when its status is `ok`, `peakVramMiB` is known and a raw estimate is stored. Each
sample has: model id, model file size (a replaced file under the same id drops its samples), llama.cpp build
(`run.engineVersion`), the GPUs present (index and name), the memory-relevant config, the raw estimate (total and per
GPU), the measured peak per GPU, the context the server reported, the prompt length, the free VRAM per GPU before the
load, and the run date.

**New fields saved by the benchmark.** Old runs lack them and are read with fallbacks:

- `estimate.perGpu`: raw bytes per GPU index.
- `estimate.kvBytes` and `estimate.contextLength`.
- `baselineFree`: free MiB per GPU before the load. The VRAM meter already reads the used memory at that point.
- `offloadedLayers`: "offloaded N/M layers to GPU" parsed from llama-server's log, if the line is there
  (`src/main/bench/runner.ts`).

**Memory-relevant config**: the load config without `sampling`, `seed`, `threads`, `draftMinTokens`, `draftPMin`,
`draftSampling`, `chatTemplateFile` and `useMlock`, and without the later fields `moeCacheKeep`, `ngramSuffix`,
`decensor`, `decensorFile`, `decensorStrength`, `thinking`, `reasoningEffort` and `thinkingBudget`. Any other field that
differs means *not the same settings*.
This errs toward no match: an unknown field can only stop a match, never make a false one.

**Which samples count**

- Samples taken with a different set of GPUs than now are ignored.
- Samples from another llama.cpp build are used only when none from the current build exist, and the note says so.
- Outliers are dropped in a pool of three or more: a sample more than 25 % away from the median of its pool.

**Fit-dependent samples.** A measurement shows what llama.cpp chose to load at that moment, not what the settings
need, when any of these hold:

- `gpuLayers: 'auto'`, because llama.cpp's fit may have offloaded fewer layers. Such a sample counts only when
  `offloadedLayers` shows every layer on the GPU.
- `contextLength: null`, because fit chose the context. The raw estimate also leaves the KV cache out then.
- Split mode auto over more than one GPU, because the shares followed free memory at that moment. These count for
  the total only, not per GPU.

These samples are left out of the correction pool (section 4). An exact match (section 3) may still use them.

### 3. Exact match: show the measurement

The sample matches when it has the same memory-relevant config, the same model file and the same GPUs.

- Measured value: the **highest** peak among matching samples from the newest build that has any, not the newest
  sample. One low reading, for example while another program freed VRAM during the run, must not turn `tight` into
  `fits`.
- `gpuBytes` and `perGpu[].bytes` come from that measurement. The verdict compares them with today's free memory.
- Auto context or auto GPU layers: llama.cpp's fit decided by the free memory at that run. The match counts only
  when every GPU has at least as much free memory now as `baselineFree` recorded; otherwise section 4 applies.
  Benchmarks unload every model first, so this test often fails when another model is loaded. That is intended.
- Old runs without `baselineFree` never count as an exact match for auto settings.

### 4. No exact match: corrected estimate

- **Pool**: the model's samples with the same *placement*: `gpuLayers`, `cpuMoe`, `overrideTensors`, `splitMode`,
  `mainGpu`, `tensorSplit`, `useMmproj` / `mmprojOnCpu`, `useDraft` / `draftGpu` / `draftFile`, `extraArgs`, and the
  same adapters. Context
  length and KV cache type may differ. Samples with the same `batchSize` and `ubatchSize` are used first, if any exist
  (non-Inkling estimates ignore both, so they may move the error); otherwise the whole pool. Fit-dependent samples are
  left out (section 2).
- **Correction**: a fixed offset per GPU, `peak − raw`, taking the **highest** offset in the pool (the most cautious
  one). It is added to the raw per-GPU bytes. With an auto split over several GPUs, or for old samples without a raw
  per-GPU figure, the offset is taken and applied on the total and spread by the raw shares.
- **Empty pool**: no correction. The raw estimate is shown with no note.

### 5. What the screens show

New optional field on `MemoryEstimate`:
`calibration?: { kind: 'measured' | 'corrected'; rawGpuBytes: number; samples: number; newest: number; promptTokens: number; otherBuild: boolean; offsetBytes: number }`.

`EstimateView` (`src/renderer/src/components/models/EstimateView.tsx`) is used by the model picker and load dialog,
My Models, mode settings and the Writing benchmark setup. It shows under the GPU figure:

- measured: "Measured in a benchmark on 28 Nov with a 2K prompt: 13.9 GB (estimate 20.8 GB)"
- corrected: "Corrected from 5 benchmark results: −6.8 GB (plain estimate 20.8 GB)"
- "from an older llama.cpp build" when `otherBuild`.

Colours, type and spacing come from the RulZ AI Tools design guide, read at build time. The benchmark results table
keeps comparing with the raw estimate.

### 6. Where samples live

Samples are read from `benchmarks.json`, which keeps the newest 100 runs across all models. A correction disappears
when its runs rotate out or are removed. Removing a run is also how to throw away a bad measurement. The README says
so. A separate sample store is not part of this plan.

## Known limits

- **The peak may be read low.** A benchmark prompt is 512, 2048 or 8192 tokens. Buffers that grow with the real
  prompt (Inkling's scratch buffer grows with context and micro-batch) may peak higher in use than in the benchmark,
  and nvidia-smi is read about every 0.5 s. The owner chose verdicts that follow the measurement both ways, so a
  lower measurement can make a setting show as fitting that runs out of memory on a long prompt. The note always says
  which prompt length was measured.
- Other programs using the GPU during a benchmark change the measurement. The highest-offset and outlier rules damp
  this, but do not remove it.
- Only benchmarked models gain anything. Normal loads are not measured.

## Out of scope

Rental estimates; measuring normal loads; a separate sample store. The free-memory sum of models about to be
unloaded (`freeMemory` in `index.ts`) uses each instance's stored estimate, which will now be the calibrated one.
That is the better number, and nothing else changes there.

## Tests

- `tests/calibration.test.ts` (pure):
  - an exact match wins; the highest matching peak is used, not the newest;
  - a field outside the ignore list stops a match; a replaced model file or other GPUs drop samples;
  - another build is used only as a fallback and is flagged;
  - fit-dependent samples (auto context, auto layers without `offloadedLayers`, auto multi-GPU split per GPU) stay
    out of the pool; an auto exact match needs today's free memory to be at least `baselineFree`;
  - the offset is taken from same-placement samples only, the highest one, outliers dropped, same batch sizes first;
  - verdicts move both ways: a lower measurement turns `tight` into `fits`, a higher one turns `fits` into `tight`;
  - no samples returns the raw estimate unchanged.
- Bench store: old runs without the new fields still load; the new fields round-trip.
- Runner: the stored estimate is raw; skipping uses the calibrated verdict; a sample from earlier in the same run is
  used.
- Renderer: `EstimateView` lines for measured, corrected and older build.
- Fixture: the three real Inkling runs above (numbers only) as a regression case. f16 at 64K, single GPU, should come
  out `fits` once the GPU has about 14.7 GB free (13,983 MiB measured, within 95 %), where the raw estimate says
  `tight`.

## Staffing and release

- Level 2 (several modules, a real design choice). Codex builds, then a review by an agent from another provider.
- The orchestrator checks the result.
- Minor version bump of RulZ LLM Suite, a README section under the load-settings benchmark, and a wiki update as
  `.claude/ship.json` says.
