import { createElement, type ComponentType, type ReactNode } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { BENCH_AXIS_KEYS, comboConfig, headlineOf, type BenchKindResult, type BenchResult, type BenchmarkRun } from '../src/shared/benchmark'
import type { EngineBuildChoice, LoadConfig, ModelEntry } from '../src/shared/types'
import {
  aboutAsFastNote,
  calibrationNote,
  availableAxes,
  axisChoices,
  axisValues,
  baseSummary,
  benchGpuList,
  benchHasDraft,
  buildBenchRequest,
  defaultBenchForm,
  draftDetail,
  etaMs,
  fmtGbFromBytes,
  fmtMiB,
  fmtMs,
  fmtRatioPct,
  fmtSignedPct,
  fmtTps,
  fmtTpsRange,
  insertRunIfAbsent,
  isOldPromptRun,
  kindDetail,
  mergeRun,
  noisyNote,
  OLD_PROMPT_NOTE,
  parseLimitList,
  parseNumberList,
  runKinds,
  runProgress,
  runSizeNote,
  runsForModel,
  toggleKind,
  upsertRun,
  vramDiffPct
} from '../src/renderer/src/lib/bench'

// The stores behind the benchmark page read window and localStorage when they load.
;(globalThis as unknown as { window: unknown }).window = { rulz: { invoke: async () => undefined, on: () => () => undefined }, addEventListener: () => undefined, matchMedia: () => ({ matches: true, addEventListener: () => undefined }) }
;(globalThis as unknown as { localStorage: unknown }).localStorage = { getItem: () => null, setItem: () => undefined, removeItem: () => undefined }

const base = {
  contextLength: null,
  gpuLayers: 'auto',
  cpuMoe: 'off',
  cacheTypeK: 'f16',
  cacheTypeV: 'f16',
  flashAttention: 'auto',
  batchSize: null,
  ubatchSize: null,
  useDraft: false,
  draftTokens: null,
  adapters: [],
  sampling: {}
} as unknown as LoadConfig

const ctx = (available = availableAxes({ moe: false, hasDraft: false })) => ({ modelId: 'm.gguf', base, available })

describe('parseNumberList', () => {
  it('reads commas, spaces and a k suffix, and drops duplicates', () => {
    expect(parseNumberList('8192, 32k  8192;4096')).toEqual({ numbers: [8192, 32768, 4096], bad: [] })
  })
  it('reports entries that are not whole numbers in range', () => {
    const r = parseNumberList('10, abc, 1.5, -3, 0, 20', 1)
    expect(r.numbers).toEqual([10, 20])
    expect(r.bad).toEqual(['abc', '1.5', '-3', '0'])
  })
  it('accepts 0 when the minimum allows it', () => {
    expect(parseNumberList('0, 12', 0).numbers).toEqual([0, 12])
  })
  it('is empty for blank text', () => {
    expect(parseNumberList('  , ')).toEqual({ numbers: [], bad: [] })
  })
})

describe('axes of a model', () => {
  it('offers MoE offload only for expert models and draft only with a draft', () => {
    // Faster repeated text is offered for every model; the GPU spread and the build only when there is a choice.
    expect(availableAxes({ moe: false, hasDraft: false })).toEqual(['gpuLayers', 'cacheType', 'ngramSuffix', 'contextLength', 'batchSize', 'ubatchSize'])
    const all = availableAxes({ moe: true, hasDraft: true })
    expect(all).toContain('cpuMoe')
    expect(all).toContain('draft')
    expect(all).toContain('draftPMin')
  })
  it('turns ticked choices and typed numbers into values in try order', () => {
    const f = defaultBenchForm()
    expect(axisValues('gpuLayers', { vary: true, picks: ['all', 'auto'], custom: '20' }).values).toEqual(['auto', 'all', 20])
    expect(axisValues('contextLength', f.axes.contextLength).values).toEqual([null, 8192, 32768])
    expect(axisValues('batchSize', f.axes.batchSize).values).toEqual([null, 512, 2048])
    expect(axisValues('draft', f.axes.draft).values).toEqual(['off', 2, 3])
    expect(axisValues('draftPMin', f.axes.draftPMin)).toEqual({ values: [null, 0.35, 0.45], bad: [] })
    expect(axisValues('draftPMin', { vary: true, picks: [], custom: '0; .5 1 0.50 1.2 -0.1 40% x' })).toEqual({ values: [0, 0.5, 1], bad: ['1.2', '-0.1', '40%', 'x'] })
    expect(axisValues('cacheType', f.axes.cacheType)).toEqual({ values: ['f16', 'q8_0'], bad: [] })
  })
})

describe('buildBenchRequest', () => {
  it('has no axes and no problem when nothing varies', () => {
    const b = buildBenchRequest(defaultBenchForm(), ctx())
    expect(b.request.axes).toEqual([])
    expect(b.problem).toBeNull()
    // Every kind of text is ticked to start with.
    expect(b.request.prompt).toEqual({ promptTokens: 2048, genTokens: 128, repeats: 2, kinds: ['conversation', 'structured', 'prose'] })
    expect(b.request.skipLikelyOom).toBe(true)
  })
  it('builds the varied axes and trims the label', () => {
    const form = defaultBenchForm()
    form.axes.gpuLayers.vary = true
    form.axes.cacheType.vary = true
    form.label = '  test  '
    const b = buildBenchRequest(form, ctx())
    expect(b.request.axes.map((a) => a.key)).toEqual(['gpuLayers', 'cacheType'])
    expect(b.request.label).toBe('test')
    expect(b.problem).toBeNull()
  })
  it('leaves out settings the model cannot vary', () => {
    const form = defaultBenchForm()
    form.axes.cpuMoe.vary = true
    form.axes.draft.vary = true
    expect(buildBenchRequest(form, ctx()).request.axes).toEqual([])
    const moe = buildBenchRequest(form, ctx(availableAxes({ moe: true, hasDraft: true })))
    expect(moe.request.axes.map((a) => a.key)).toEqual(['cpuMoe', 'draft'])
  })
  it('reports unreadable numbers by setting name', () => {
    const form = defaultBenchForm()
    form.axes.contextLength.vary = true
    form.axes.contextLength.custom = '8192, lots'
    expect(buildBenchRequest(form, ctx()).problem).toBe('Context: cannot use "lots".')
  })
  it('reports a varied setting with no values, too many combinations and bad prompts', () => {
    const form = defaultBenchForm()
    form.axes.cacheType.vary = true
    form.axes.cacheType.picks = []
    expect(buildBenchRequest(form, ctx()).problem).toContain('Pick at least one value for KV cache')

    const big = defaultBenchForm()
    big.axes.gpuLayers.vary = true
    big.axes.gpuLayers.custom = '10, 20, 30'
    big.axes.contextLength.vary = true
    big.axes.contextLength.custom = '1024, 2048, 4096'
    big.axes.batchSize.vary = true
    big.axes.batchSize.custom = '64, 128, 256'
    expect(buildBenchRequest(big, ctx()).problem).toContain('combinations')

    const bad = defaultBenchForm()
    bad.repeats = 0
    expect(buildBenchRequest(bad, ctx()).problem).toContain('Repeats')
  })
  it('summarizes the base settings', () => {
    expect(baseSummary(base)).toBe('GPU layers auto · context auto · KV cache f16 · flash attention auto · no draft · batch default/default')
    expect(baseSummary({ ...base, useDraft: true, draftTokens: 'auto' })).toContain('· draft auto ·')
    expect(baseSummary({ ...base, useDraft: true, draftTokens: 7, draftPMin: 0.4 })).toContain('· draft 7 (minimum confidence 0.4) ·')
  })
})

describe('formatting', () => {
  it('formats times, speeds and shares', () => {
    expect(fmtMs(850)).toBe('850 ms')
    expect(fmtMs(1250)).toBe('1.25 s')
    expect(fmtMs(125_000)).toBe('2m 5s')
    expect(fmtMs(undefined)).toBe('—')
    expect(fmtTps(41.234)).toBe('41.2')
    expect(fmtTps(undefined)).toBe('—')
    expect(fmtRatioPct(0.724)).toBe('72%')
    expect(fmtRatioPct(null)).toBe('—')
  })
  it('formats memory as GB', () => {
    expect(fmtMiB(2048)).toBe('2.0 GB')
    expect(fmtMiB(null)).toBe('—')
    expect(fmtGbFromBytes(3 * 1024 ** 3)).toBe('3.0 GB')
  })
  it('compares measured and estimated VRAM', () => {
    expect(vramDiffPct(1100, 1000 * 1024 * 1024)).toBeCloseTo(10)
    expect(vramDiffPct(900, 1000 * 1024 * 1024)).toBeCloseTo(-10)
    expect(vramDiffPct(null, 1000)).toBeNull()
    expect(vramDiffPct(1000, 0)).toBeNull()
    expect(fmtSignedPct(10.4)).toBe('+10%')
    expect(fmtSignedPct(-12.6)).toBe('-13%')
    expect(fmtSignedPct(0.2)).toBe('0%')
    expect(fmtSignedPct(null)).toBe('—')
  })
})

const res = (status: BenchResult['status']): BenchResult => ({ combo: {}, status })
const run = (id: string, modelId: string, startedAt: number, statuses: BenchResult['status'][], status: BenchmarkRun['status'] = 'running'): BenchmarkRun => ({
  id,
  modelId,
  modelName: modelId,
  label: '',
  startedAt,
  status,
  base,
  axes: [],
  prompt: { promptTokens: 2048, genTokens: 128, repeats: 2 },
  skipLikelyOom: true,
  results: statuses.map(res)
})

describe('progress and ETA', () => {
  it('counts combinations that are over', () => {
    expect(runProgress(run('a', 'm', 0, ['ok', 'failed', 'skipped', 'stopped', 'running', 'pending']))).toEqual({ done: 4, total: 6 })
  })
  it('estimates from the average time per finished combination', () => {
    const r = run('a', 'm', 1000, ['ok', 'ok', 'running', 'pending'])
    expect(etaMs(r, 1000 + 60_000)).toBe(60_000) // 30 s each, two left
  })
  it('has no estimate before the first one finishes, at the end, or when the run is over', () => {
    expect(etaMs(run('a', 'm', 0, ['running', 'pending']), 5000)).toBeNull()
    expect(etaMs(run('a', 'm', 0, ['ok', 'ok']), 5000)).toBeNull()
    expect(etaMs(run('a', 'm', 0, ['ok', 'pending'], 'stopped'), 5000)).toBeNull()
  })
})

describe('run list', () => {
  it('replaces a run by id or adds it, newest first', () => {
    const a = run('a', 'm', 100, ['ok'])
    const b = run('b', 'm', 200, ['ok'])
    expect(upsertRun([a], b).map((r) => r.id)).toEqual(['b', 'a'])
    const a2 = { ...a, label: 'x' }
    const out = upsertRun([b, a], a2)
    expect(out.map((r) => r.id)).toEqual(['b', 'a'])
    expect(out[1].label).toBe('x')
  })
  it('keeps one model’s runs', () => {
    const list = [run('a', 'm1', 1, []), run('b', 'm2', 2, []), run('c', 'm1', 3, [])]
    expect(runsForModel(list, 'm1').map((r) => r.id)).toEqual(['c', 'a'])
  })
})

describe('late replies', () => {
  const old = run('a', 'm', 100, ['pending', 'pending'])
  const mid = run('a', 'm', 100, ['ok', 'running'])
  const over = run('a', 'm', 100, ['ok', 'ok'], 'done')
  it('keeps a run that is further along over an older copy', () => {
    expect(mergeRun([over], old)).toEqual([over])
    expect(mergeRun([over], mid)[0]).toBe(over)
    expect(mergeRun([mid], old)[0]).toBe(mid)
  })
  it('takes a newer copy, and adds an unknown run', () => {
    expect(mergeRun([old], mid)[0]).toBe(mid)
    expect(mergeRun([mid], over)[0]).toBe(over)
    expect(mergeRun([], old)).toEqual([old])
  })
  it('does not let the start reply replace a run an event already brought', () => {
    expect(insertRunIfAbsent([over], old)[0]).toBe(over)
    expect(insertRunIfAbsent([], old)).toEqual([old])
  })
})


describe('calibration note', () => {
  it('describes measured and corrected results', () => {
    const calibration = { kind: 'measured' as const, rawGpuBytes: 20, samples: 1, newest: Date.UTC(2026, 10, 28, 12), promptTokens: 2048, otherBuild: true, offsetBytes: -7 }
    const estimate = { gpuBytes: 13, calibration } as import('../src/shared/types').MemoryEstimate
    expect(calibrationNote(estimate, String)).toContain('with a 2K prompt: 13 (estimate 20)')
    expect(calibrationNote({ ...estimate, calibration: { ...calibration, kind: 'corrected', samples: 5 } }, String)).toBe('Corrected from 5 benchmark results with a 2K prompt: -7 (plain estimate 20)')
  })
})

describe('the newer load settings in the setup form', () => {
  const builds: EngineBuildChoice[] = [
    { dir: '', source: 'app', ok: true, version: '13411 (aaaaaaa)' },
    { dir: 'C:/engines/b13500', source: 'updater', ok: true, version: '13500 (bbbbbbb)' },
    { dir: 'C:/engines/broken', source: 'updater', ok: false }
  ]
  const gpus = [
    { index: 0, name: 'RTX 5090' },
    { index: 1, name: 'RTX 5060 Ti' }
  ]
  const all = availableAxes({ moe: true, hasDraft: true, gpuCount: 2, buildCount: 2 })

  describe('which settings are offered', () => {
    it('offers faster repeated text for every model', () => {
      expect(availableAxes({ moe: false, hasDraft: false })).toContain('ngramSuffix')
    })
    it('offers the GPU spread only with two or more GPUs', () => {
      expect(availableAxes({ moe: false, hasDraft: false })).not.toContain('gpus')
      expect(availableAxes({ moe: false, hasDraft: false, gpuCount: 1 })).not.toContain('gpus')
      expect(availableAxes({ moe: false, hasDraft: false, gpuCount: 2 })).toContain('gpus')
    })
    it('offers the build only when there is more than one working build', () => {
      expect(availableAxes({ moe: false, hasDraft: false })).not.toContain('engineDir')
      expect(availableAxes({ moe: false, hasDraft: false, buildCount: 1 })).not.toContain('engineDir')
      expect(availableAxes({ moe: false, hasDraft: false, buildCount: 2 })).toContain('engineDir')
    })
    it('has a form entry for every setting', () => {
      const f = defaultBenchForm()
      for (const k of BENCH_AXIS_KEYS) expect(f.axes[k], k).toBeDefined()
      expect(all).toEqual([...BENCH_AXIS_KEYS])
    })
  })

  describe('GPU choices', () => {
    it('lists all cards, each card alone and each card filled first', () => {
      expect(axisChoices('gpus', { gpus }).map((c) => c.id)).toEqual(['auto', 'single:0', 'single:1', 'fill:0', 'fill:1'])
      expect(axisChoices('gpus', { gpus })[0].label).toBe('Split across all GPUs')
      expect(axisChoices('gpus', { gpus })[2].label).toBe('Only GPU 1 (RTX 5060 Ti)')
      expect(axisChoices('gpus', { gpus })[4].label).toBe('Fill GPU 1 first (RTX 5060 Ti)')
    })
    it('lists the GPUs the way the load form does', () => {
      expect(benchGpuList([{ name: 'A' }, { name: 'B' }], [{ index: 5, name: 'X' }])).toEqual([{ index: 0, name: 'A' }, { index: 1, name: 'B' }])
      expect(benchGpuList([], [{ index: 5, name: 'X' }])).toEqual([{ index: 5, name: 'X' }])
      expect(benchGpuList(undefined, undefined)).toEqual([])
    })
    it('turns picks into values: a Fill card makes one value for each typed limit', () => {
      const f = { vary: true, picks: ['auto', 'single:1', 'fill:1'], custom: '10, 12.5' }
      expect(axisValues('gpus', f, { gpus })).toEqual({
        values: [
          { mode: 'auto' },
          { mode: 'single', gpu: 1 },
          { mode: 'fill', gpu: 1, limitGb: 10 },
          { mode: 'fill', gpu: 1, limitGb: 12.5 }
        ],
        bad: []
      })
    })
    it('reads empty limits as the automatic limit, and "auto" in a list as one more value', () => {
      expect(axisValues('gpus', { vary: true, picks: ['fill:0'], custom: '' }, { gpus }).values).toEqual([{ mode: 'fill', gpu: 0, limitGb: null }])
      expect(axisValues('gpus', { vary: true, picks: ['fill:0'], custom: 'auto, 8' }, { gpus }).values).toEqual([
        { mode: 'fill', gpu: 0, limitGb: null },
        { mode: 'fill', gpu: 0, limitGb: 8 }
      ])
    })
    it('makes one value per ticked Fill card and limit', () => {
      const v = axisValues('gpus', { vary: true, picks: ['fill:0', 'fill:1'], custom: '10, 12' }, { gpus }).values
      expect(v).toHaveLength(4)
    })
    it('ignores typed limits when no Fill card is ticked, and drops cards the PC does not have', () => {
      const r = axisValues('gpus', { vary: true, picks: ['single:0', 'single:7'], custom: 'lots' }, { gpus })
      expect(r).toEqual({ values: [{ mode: 'single', gpu: 0 }], bad: [] })
    })
    it('reports limits that are not numbers above 0', () => {
      expect(axisValues('gpus', { vary: true, picks: ['fill:0'], custom: '10, abc, 0, -2, 9999' }, { gpus }).bad).toEqual(['abc', '0', '-2', '9999'])
    })
  })

  describe('parseLimitList', () => {
    it('reads decimals, auto and separators, and drops repeats', () => {
      expect(parseLimitList('10, 12.5;auto  10 AUTO 0.5')).toEqual({ limits: [10, 12.5, null, 0.5], bad: [] })
      expect(parseLimitList('  ')).toEqual({ limits: [], bad: [] })
    })
    it('reports what it cannot read', () => {
      expect(parseLimitList('1e3, .5, 5., 12GB, 0, 0.4, 1024.5')).toEqual({ limits: [], bad: ['1e3', '.5', '5.', '12GB', '0', '0.4', '1024.5'] })
      expect(parseLimitList('1024').limits).toEqual([1024])
    })
  })

  describe('MoE offload, repeated text and builds', () => {
    it('offers the automatic GPU cache with the MoE offload values', () => {
      expect(axisChoices('cpuMoe').map((c) => c.id)).toEqual(['off', 'all', 'cache'])
      expect(axisValues('cpuMoe', { vary: true, picks: ['off', 'cache'], custom: '12' }).values).toEqual(['off', 'cache', 12])
    })
    it('turns repeated text into off and on', () => {
      expect(axisValues('ngramSuffix', defaultBenchForm().axes.ngramSuffix).values).toEqual([false, true])
      expect(axisValues('ngramSuffix', { vary: true, picks: ['on'], custom: '' }).values).toEqual([true])
    })
    it('lists the working builds by name and turns picks into folders', () => {
      expect(axisChoices('engineDir', { builds })).toEqual([
        { id: '', label: 'App engine b13411' },
        { id: 'C:/engines/b13500', label: 'b13500' }
      ])
      expect(axisValues('engineDir', { vary: true, picks: ['', 'C:/engines/b13500'], custom: '' }, { builds }).values).toEqual(['', 'C:/engines/b13500'])
      // A build that went away since the form was filled in is not sent.
      expect(axisValues('engineDir', { vary: true, picks: ['C:/engines/gone', 'C:/engines/broken'], custom: '' }, { builds }).values).toEqual([])
      expect(axisValues('engineDir', defaultBenchForm().axes.engineDir, { builds }).values).toEqual([''])
    })
  })

  describe('building the request', () => {
    const ctx = (extra = {}) => ({ modelId: 'm.gguf', base, available: all, gpus, builds, ...extra })
    it('builds the new axes in setting order', () => {
      const form = defaultBenchForm()
      for (const k of ['gpus', 'cpuMoe', 'ngramSuffix', 'engineDir'] as const) form.axes[k].vary = true
      form.axes.gpus.picks = ['auto', 'fill:1']
      form.axes.gpus.custom = '12'
      form.axes.engineDir.picks = ['', 'C:/engines/b13500']
      form.axes.cpuMoe.picks = ['off', 'cache']
      const b = buildBenchRequest(form, ctx())
      expect(b.problem).toBeNull()
      expect(b.request.axes).toEqual([
        { key: 'gpus', values: [{ mode: 'auto' }, { mode: 'fill', gpu: 1, limitGb: 12 }] },
        { key: 'cpuMoe', values: ['off', 'cache'] },
        { key: 'ngramSuffix', values: [false, true] },
        { key: 'engineDir', values: ['', 'C:/engines/b13500'] }
      ])
    })
    it('leaves out the GPU spread and the build when they are not offered', () => {
      const form = defaultBenchForm()
      form.axes.gpus.vary = true
      form.axes.engineDir.vary = true
      expect(buildBenchRequest(form, ctx({ available: availableAxes({ moe: false, hasDraft: false }) })).request.axes).toEqual([])
    })
    it('reports unreadable limits by setting name', () => {
      const form = defaultBenchForm()
      form.axes.gpus.vary = true
      form.axes.gpus.picks = ['fill:0']
      form.axes.gpus.custom = '10, lots'
      expect(buildBenchRequest(form, ctx()).problem).toBe('GPUs: cannot use "lots".')
    })
    it('counts the new values toward the 8 per setting and 48 combinations', () => {
      const form = defaultBenchForm()
      form.axes.gpus.vary = true
      form.axes.gpus.picks = ['fill:0', 'fill:1']
      form.axes.gpus.custom = '8, 10, 12, 14, 16'
      expect(buildBenchRequest(form, ctx()).problem).toBe('At most 8 values for GPUs.')
      form.axes.gpus.custom = '8, 10'
      form.axes.cpuMoe.vary = true
      form.axes.cpuMoe.picks = ['off', 'all', 'cache']
      form.axes.ngramSuffix.vary = true
      form.axes.cacheType.vary = true
      // 4 x 3 x 2 x 2 = 48 is the most allowed; one more setting is over.
      expect(buildBenchRequest(form, ctx()).problem).toBeNull()
      form.axes.batchSize.vary = true
      expect(buildBenchRequest(form, ctx()).problem).toContain('combinations; at most 48')
    })
  })

  describe('the draft', () => {
    const lib = (extra: Partial<ModelEntry> = {}): ModelEntry => ({ id: 'a/m.gguf', name: 'm', folder: 'a', path: 'C:/m/a/m.gguf', files: [], sizeBytes: 1, modifiedAt: 1, info: { architecture: 'llama', hasChatTemplate: true }, ...extra })
    const baseCfg = (extra: Partial<LoadConfig> = {}): LoadConfig => ({ ...base, draftFile: null, ...extra }) as LoadConfig
    it('can be varied for a model with built-in MTP layers', () => {
      const m = lib({ info: { architecture: 'qwen', hasChatTemplate: true, mtpLayers: 1 }, draft: { path: 'C:/m/a/m.gguf', sizeBytes: 0, kind: 'mtp', builtIn: true } })
      expect(benchHasDraft(m, baseCfg(), [m])).toBe(true)
      expect(benchHasDraft(m, baseCfg({ draftFile: 'builtin' }), [m])).toBe(true)
    })
    it('can be varied for a draft file found with the model', () => {
      const m = lib({ draft: { path: 'C:/m/a/mtp-m.gguf', sizeBytes: 5, kind: 'mtp' } })
      expect(benchHasDraft(m, baseCfg(), [m])).toBe(true)
    })
    it('can be varied for a model that only has a draft file chosen in its saved settings', () => {
      const m = lib()
      expect(benchHasDraft(m, baseCfg(), [m])).toBe(false)
      expect(benchHasDraft(m, baseCfg({ draftFile: 'C:/drafts/m-eagle3.gguf' }), [m])).toBe(true)
      const other = lib({ id: 'b/o.gguf', path: 'C:/m/b/o.gguf', draftSidecar: { path: 'C:/drafts/x.gguf', sizeBytes: 2, kind: 'dflash' } })
      expect(benchHasDraft(m, baseCfg({ draftFile: 'C:/drafts/x.gguf' }), [m, other])).toBe(true)
    })
    it('cannot be varied when the chosen draft is not there, or the model\'s draft has no kind', () => {
      expect(benchHasDraft(lib({ draft: { path: 'C:/d.gguf', sizeBytes: 1 } }), baseCfg(), [])).toBe(false)
      expect(benchHasDraft(lib({ draft: { path: 'C:/d.gguf', sizeBytes: 1 } }), null, [])).toBe(false)
      expect(benchHasDraft(lib({ draft: { path: 'C:/d.gguf', sizeBytes: 1, kind: 'mtp' } }), null, [])).toBe(true)
      // 'builtin' on a model without MTP layers resolves to nothing.
      expect(benchHasDraft(lib(), baseCfg({ draftFile: 'builtin' }), [])).toBe(false)
    })
  })

  describe('the starting settings line', () => {
    it('says nothing about GPUs and builds that are plain', () => {
      expect(baseSummary({ ...base, splitMode: 'auto', engineDir: '' } as LoadConfig)).toBe('GPU layers auto · context auto · KV cache f16 · flash attention auto · no draft · batch default/default')
    })
    it('mentions the cache, repeated text, the GPU spread and the build when the base has them', () => {
      const s = baseSummary({ ...base, moeCache: true, ngramSuffix: true, splitMode: 'fill', mainGpu: 1, fillLimitGb: 12, engineDir: 'C:/engines/b13500' } as LoadConfig, { 'C:/engines/b13500': 'b13500' })
      expect(s).toContain('fill GPU 1 first (up to 12 GB)')
      expect(s).toContain('automatic MoE GPU cache')
      expect(s).toContain('faster repeated text')
      expect(s).toContain('llama.cpp b13500')
      expect(s).not.toContain('C:/engines')
      expect(baseSummary({ ...base, splitMode: 'fill', mainGpu: 0, fillLimitGb: null } as LoadConfig)).toContain('fill GPU 0 first (automatic limit)')
      expect(baseSummary({ ...base, splitMode: 'single', mainGpu: 1 } as LoadConfig)).toContain('only GPU 1')
      expect(baseSummary({ ...base, splitMode: 'custom', tensorSplit: '3,1' } as LoadConfig)).toContain('GPU split 3,1')
      expect(baseSummary({ ...base, engineDir: 'C:/engines/b13500' } as LoadConfig)).toContain('llama.cpp b13500')
    })
  })

  describe('saving a result as the model\'s settings', () => {
    it('carries every new setting of the combination', () => {
      const cfg = comboConfig(
        { ...base, splitMode: 'auto', mainGpu: 0, fillLimitGb: null, moeCache: false, ngramSuffix: false, engineDir: '' } as LoadConfig,
        { gpus: { mode: 'fill', gpu: 1, limitGb: 12 }, cpuMoe: 'cache', ngramSuffix: true, engineDir: 'C:/engines/b13500' }
      )
      expect([cfg.splitMode, cfg.mainGpu, cfg.fillLimitGb, cfg.moeCache, cfg.cpuMoe, cfg.ngramSuffix, cfg.engineDir]).toEqual(['fill', 1, 12, true, 'off', true, 'C:/engines/b13500'])
    })
  })
})

describe('kinds of text', () => {
  const kind = (median: number, min = median, max = median, draft: [number, number, number] | null = null): BenchKindResult => ({
    genTps: { median, min, max },
    draftAcceptance: draft && { median: draft[0], min: draft[1], max: draft[2] }
  })
  const row = (kinds: NonNullable<BenchResult['kinds']>, extra: Partial<BenchResult> = {}): BenchResult => ({ combo: {}, status: 'ok', kinds, ...headlineOf(kinds), ...extra })

  describe('in the setup form', () => {
    it('sends the ticked kinds in the fixed order, whatever order they were ticked in', () => {
      const form = defaultBenchForm()
      expect(form.kinds).toEqual(['conversation', 'structured', 'prose'])
      form.kinds = ['prose', 'conversation']
      const b = buildBenchRequest(form, ctx())
      expect(b.request.prompt.kinds).toEqual(['conversation', 'prose'])
      expect(b.problem).toBeNull()
    })
    it('keeps the last ticked kind ticked', () => {
      expect(toggleKind(['conversation', 'structured', 'prose'], 'structured', false)).toEqual(['conversation', 'prose'])
      expect(toggleKind(['conversation', 'prose'], 'conversation', false)).toEqual(['prose'])
      expect(toggleKind(['prose'], 'prose', false)).toEqual(['prose'])
      expect(toggleKind(['prose'], 'conversation', true)).toEqual(['conversation', 'prose'])
      expect(toggleKind(['copy'], 'prose', true)).toEqual(['prose', 'copy'])
      expect(toggleKind(['prose'], 'prose', true)).toEqual(['prose'])
    })
    it('cannot start without a kind, if a form ever had none', () => {
      const form = defaultBenchForm()
      form.kinds = []
      expect(buildBenchRequest(form, ctx()).problem).toBe('Pick at least one kind of text to write.')
    })
    it('says how many timed requests a combination takes: the repeats for every kind', () => {
      expect(runSizeNote(6, 2, 3)).toBe('6 combinations, each 6 timed requests (2 for each of the 3 kinds of text) after a warm-up')
      expect(runSizeNote(1, 1, 2)).toBe('1 combination, each 2 timed requests (1 for each of the 2 kinds of text) after a warm-up')
      expect(runSizeNote(4, 3, 1)).toBe('4 combinations, each 3 timed requests after a warm-up')
      expect(runSizeNote(1, 1, 1)).toBe('1 combination, each 1 timed request after a warm-up')
    })
    it('still stops at 48 combinations with every kind ticked', () => {
      const form = defaultBenchForm()
      form.axes.gpuLayers.vary = true
      form.axes.gpuLayers.custom = '10, 20, 30, 40' // auto, all and four numbers
      form.axes.cacheType.vary = true
      form.axes.cacheType.picks = ['f16', 'q8_0']
      form.axes.ngramSuffix.vary = true
      form.axes.batchSize.vary = true
      form.axes.batchSize.custom = '512'
      // 6 x 2 x 2 x 2 = 48 is the most allowed, kinds or not.
      expect(buildBenchRequest(form, ctx()).problem).toBeNull()
      form.axes.batchSize.custom = '512, 2048'
      expect(buildBenchRequest(form, ctx()).problem).toBe('72 combinations; at most 48. Remove some values.')
    })
  })

  describe('in the results', () => {
    it('knows a run from before the kinds by its prompt', () => {
      const old = run('a', 'm', 0, ['ok'])
      expect(runKinds(old)).toEqual([])
      expect(isOldPromptRun(old)).toBe(true)
      const fresh = { ...old, prompt: { ...old.prompt, kinds: ['prose', 'conversation'] as BenchmarkRun['prompt']['kinds'] } }
      expect(runKinds(fresh)).toEqual(['conversation', 'prose'])
      expect(isOldPromptRun(fresh)).toBe(false)
      expect(OLD_PROMPT_NOTE).toMatch(/one sentence repeated/)
    })
    it('describes one kind: its range over the repeats, whether it is noisy, and its draft hit', () => {
      expect(fmtTpsRange({ min: 40.04, max: 43 })).toBe('40.0 to 43.0')
      expect(kindDetail('conversation', kind(41.5, 40.9, 42))).toBe('Conversation: 41.5 t/s, 40.9 to 42.0 over the repeats.')
      expect(kindDetail('structured', kind(90, 80, 95, [0.9, 0.88, 0.93]))).toBe(
        'Structured: 90.0 t/s, 80.0 to 95.0 over the repeats · noisy: the repeats differ by 17% of the middle value · draft hit 90% (88% to 93%).'
      )
      expect(kindDetail('prose', kind(30, 30, 30, [0.4, 0.4, 0.4]))).toBe('Prose: 30.0 t/s, 30.0 to 30.0 over the repeats · draft hit 40%.')
    })
    it('lists the draft hit of each kind that drafted', () => {
      expect(draftDetail(row({ conversation: kind(40, 40, 40, [0.52, 0.5, 0.6]), structured: kind(90, 90, 90, [0.94, 0.9, 0.95]), prose: kind(30) }))).toBe('Conversation 52% · Structured 94%')
      expect(draftDetail(row({ prose: kind(30) }))).toBe('')
      expect(draftDetail({})).toBe('')
    })
    it('explains the noisy mark by naming the kinds that were, and has nothing to say otherwise', () => {
      const note = noisyNote(row({ conversation: kind(40, 39.5, 41), structured: kind(90, 80, 95), prose: kind(30, 26, 31) }))
      expect(note).toMatch(/^The repeats differ by more than 10% of their middle value \(structured 80\.0 to 95\.0 t\/s, prose 26\.0 to 31\.0 t\/s\)/)
      expect(noisyNote(row({ conversation: kind(40, 39.5, 41) }))).toBe('')
      expect(noisyNote({})).toBe('')
    })
    it('explains "about as fast" with the range of the fastest row', () => {
      expect(aboutAsFastNote(row({ conversation: kind(40, 38, 41), structured: kind(100, 96, 102) }))).toBe(
        "Within the range of the fastest row's own repeats (67.0 to 71.5 t/s), so the two cannot be told apart."
      )
      expect(aboutAsFastNote({})).toBe('')
    })
  })

  describe('on the page', () => {
    // Loaded by a computed path: the node tsconfig has no JSX setting, so it cannot type-check a .tsx import.
    const paths = { results: '../src/renderer/src/components/models/BenchResults.tsx', view: '../src/renderer/src/components/models/BenchmarkView.tsx', setup: '../src/renderer/src/components/models/BenchSetup.tsx', ui: '../src/renderer/src/components/ui.tsx' }
    const load = async <T,>(path: string): Promise<T> => (await import(/* @vite-ignore */ path)) as T
    const page = async (node: ReactNode): Promise<string> => {
      const { TooltipProvider } = await load<{ TooltipProvider: ComponentType<{ children: ReactNode }> }>(paths.ui)
      return renderToStaticMarkup(createElement(TooltipProvider, null, node))
    }
    const table = async (r: BenchmarkRun): Promise<string> => {
      const { BenchTable } = await load<{ BenchTable: ComponentType<{ run: BenchmarkRun }> }>(paths.results)
      return page(createElement(BenchTable, { run: r }))
    }
    /** The text of each cell of each body row. */
    const rows = (html: string): string[][] =>
      [...html.split('<tbody>')[1].matchAll(/<tr[^>]*>(.*?)<\/tr>/g)].map((m) => [...m[1].matchAll(/<td[^>]*>(.*?)<\/td>/g)].map((c) => c[1].replace(/<svg.*?<\/svg>/g, '').replace(/<[^>]+>/g, '|').replace(/\|+/g, '|').replace(/^\||\|$/g, '')))
    const headers = (html: string): string[] => [...html.split('<tbody>')[0].matchAll(/<th[^>]*>(.*?)<\/th>/g)].map((m) => m[1].replace(/<[^>]+>/g, ''))
    const done = (r: BenchmarkRun, results: BenchResult[], prompt: BenchmarkRun['prompt'] = r.prompt): BenchmarkRun => ({ ...r, status: 'done', axes: [{ key: 'draft', values: ['off', 2, 3] }], prompt, results })

    it('shows a run saved before the kinds as it was measured, and says which prompt it used', async () => {
      const old = done(run('old', 'm', 5, []), [
        { combo: { draft: 'off' }, status: 'ok', loadMs: 900, ttftMs: 120, promptTps: 800, genTps: 40.04, draftAcceptance: null },
        { combo: { draft: 2 }, status: 'ok', loadMs: 950, ttftMs: 125, promptTps: 790, genTps: 95.5, draftAcceptance: 0.97 },
        { combo: { draft: 3 }, status: 'failed', error: 'Load failed: out of memory' }
      ])
      const html = await table(old)
      expect(html).toContain(OLD_PROMPT_NOTE.replace(/'/g, '&#x27;'))
      expect(headers(html)).toEqual(['Draft tokens', 'Status', 'Load', 'First token', 'Prompt t/s', 'Gen t/s', 'Draft hit', 'VRAM', 'Estimate', 'Diff', ''])
      const body = rows(html)
      expect(body[0]).toEqual(['off', 'Done', '900 ms', '120 ms', '800.0', '40.0', '—', '—', '—', '—', ''])
      // The fastest row is still marked; an old run has no spread, so nothing is called noisy or about as fast.
      expect(body[1]).toEqual(['2', 'Done|Fastest', '950 ms', '125 ms', '790.0', '95.5', '97%', '—', '—', '—', ''])
      expect(body[2].slice(0, 2)).toEqual(['3', 'Failed'])
      expect(body[3]).toEqual(['Load failed: out of memory'])
      expect(html).not.toMatch(/Noisy|About as fast|Conversation|Structured|Prose/)
    })

    it('shows the speed of each kind, and marks the fastest, the rows about as fast and the noisy ones', async () => {
      const kinds: BenchmarkRun['prompt'] = { promptTokens: 2048, genTokens: 128, repeats: 3, kinds: ['conversation', 'structured', 'prose'] }
      const fresh = done(
        run('new', 'm', 5, []),
        [
          row({ conversation: kind(40, 39.5, 40.5), structured: kind(60, 59, 61), prose: kind(38, 37.5, 38.2) }, { combo: { draft: 'off' } }),
          // Fastest, with a structured kind whose repeats disagree: 46 + 119 + 42 = 207, headline 69, spread 62 to 70.
          row({ conversation: kind(46, 44, 47, [0.55, 0.5, 0.6]), structured: kind(119, 100, 120, [0.95, 0.9, 0.96]), prose: kind(42, 42, 43, [0.45, 0.4, 0.5]) }, { combo: { draft: 2 } }),
          // Headline 66: inside the fastest row's spread.
          row({ conversation: kind(44, 43.5, 44.5, [0.5, 0.5, 0.5]), structured: kind(114, 113, 115, [0.9, 0.9, 0.9]), prose: kind(40, 39.5, 40.5, [0.4, 0.4, 0.4]) }, { combo: { draft: 3 } })
        ],
        kinds
      )
      const html = await table(fresh)
      expect(html).not.toContain('one sentence repeated')
      expect(headers(html)).toEqual(['Draft tokens', 'Status', 'Load', 'First token', 'Prompt t/s', 'Gen t/s', 'Conversation', 'Structured', 'Prose', 'Draft hit', 'VRAM', 'Estimate', 'Diff', ''])
      const body = rows(html)
      expect(body[0].slice(0, 2)).toEqual(['off', 'Done'])
      expect(body[0].slice(5, 10)).toEqual(['46.0', '40.0', '60.0', '38.0', '—'])
      expect(body[1].slice(0, 2)).toEqual(['2', 'Done|Fastest|Noisy'])
      expect(body[1].slice(5, 10)).toEqual(['69.0', '46.0', '119.0', '42.0', '65%'])
      expect(body[2].slice(0, 2)).toEqual(['3', 'Done|About as fast'])
      expect(body[2].slice(5, 10)).toEqual(['66.0', '44.0', '114.0', '40.0', '60%'])
      // Only the kinds that ran get a column.
      const two = await table(done(run('two', 'm', 5, []), [row({ structured: kind(60), prose: kind(38) })], { ...kinds, kinds: ['structured', 'prose'] }))
      expect(headers(two).slice(5, 9)).toEqual(['Gen t/s', 'Structured', 'Prose', 'Draft hit'])
      expect(rows(two)[0].slice(5, 9)).toEqual(['49.0', '60.0', '38.0', '—'])
    })

    it('shows a combination that is still waiting or failed without figures for the kinds', async () => {
      const kinds: BenchmarkRun['prompt'] = { promptTokens: 2048, genTokens: 128, repeats: 2, kinds: ['conversation', 'prose'] }
      const html = await table({ ...done(run('live', 'm', 5, []), [{ combo: { draft: 'off' }, status: 'running' }, { combo: { draft: 2 }, status: 'pending' }], kinds), status: 'running' })
      expect(rows(html)[0]).toEqual(['off', 'Running', '—', '—', '—', '—', '—', '—', '—', '—', '—', '—', ''])
      expect(rows(html)[1][1]).toBe('Waiting')
    })

    it('says when the conversation was laid out without the chat template', async () => {
      const kinds: BenchmarkRun['prompt'] = { promptTokens: 2048, genTokens: 128, repeats: 2, kinds: ['conversation'] }
      const plain = await table({ ...done(run('p', 'm', 5, []), [row({ conversation: kind(40) })], kinds), chatLayout: 'plain' })
      expect(plain).toContain('chat template could not be applied')
      const templated = await table({ ...done(run('t', 'm', 5, []), [row({ conversation: kind(40) })], kinds), chatLayout: 'template' })
      expect(templated).not.toContain('chat template could not be applied')
    })

    it('labels an old run in the list of past runs, and not a new one', async () => {
      const { PastRun } = await load<{ PastRun: ComponentType<{ run: BenchmarkRun; onDelete: (r: BenchmarkRun) => void }> }>(paths.view)
      const line = async (r: BenchmarkRun): Promise<string> => (await page(createElement(PastRun, { run: r, onDelete: () => undefined }))).replace(/<svg.*?<\/svg>/g, '').replace(/<[^>]+>/g, '|')
      const old = await line({ ...done(run('old', 'm', 5, []), [{ combo: { draft: 'off' }, status: 'ok', genTps: 40 }]), label: 'last month', engineVersion: 'b9000' })
      expect(old).toContain('last month')
      expect(old).toMatch(/1\/1 combinations · llama\.cpp b9000 · old repeated-sentence prompt\|/)
      expect(old).toContain('|40.0| t/s best')
      const fresh = await line({ ...done(run('new', 'm', 9, []), [row({ prose: kind(38) })], { promptTokens: 2048, genTokens: 128, repeats: 2, kinds: ['prose'] }), label: 'today', engineVersion: 'b9000' })
      expect(fresh).toMatch(/1\/1 combinations · llama\.cpp b9000\|/)
      expect(fresh).not.toContain('old repeated-sentence prompt')
      expect(fresh).toContain('|38.0| t/s best')
    })

    it('offers the kinds, all but copying ticked, and says how each is sampled and what a run costs', async () => {
      const { BenchSetup } = await load<{ BenchSetup: ComponentType<{ model: ModelEntry }> }>(paths.setup)
      const model = { id: 'm', name: 'model', folder: '', path: 'm', files: [], sizeBytes: 1, modifiedAt: 1, info: { architecture: 'llama', hasChatTemplate: true } } as ModelEntry
      const html = await page(createElement(BenchSetup, { model }))
      const form = html.split('Text to write')[1].split('Label')[0]
      expect([...form.matchAll(/<input type="checkbox"[^>]*>/g)].map((m) => /checked=""/.test(m[0]) && !/disabled/.test(m[0]))).toEqual([true, true, true, false])
      const text = form.replace(/<[^>]+>/g, '')
      expect(text).toContain('Conversation (a chat answer to a practical question)Structured (more records of a JSON list)Prose (the next part of a short story)Copying (the notes in the prompt again, word for word)')
      expect(text).toContain('Conversation and prose are written at temperature 0.6 with a fixed seed, structured text and copying at temperature 0.')
      expect(text).toContain('Copying is the best case for drafts and Faster repeated text')
      expect(text).toContain('Three kinds take about three times as long as one.')
      // Beside Start: the timed requests of a combination, for the kinds ticked.
      expect(html).toContain('each 6 timed requests (2 for each of the 3 kinds of text) after a warm-up')
      // Nothing on the form speaks of one repeated passage any more.
      expect(html).not.toMatch(/one fixed prompt|repeats one passage/i)
    })
  })
})
