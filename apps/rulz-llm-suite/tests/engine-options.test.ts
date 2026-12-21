// The fork's automatic MoE GPU cache and repeated-text speed-up (0.69.0): which options a load gets, the arguments, the settings
// that carry them, the memory estimate and what the load form says. Instances and the API routes are in the other two files.
import { mkdtempSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { LoadConfig, MemoryEstimate, ModelEntry } from '@shared/types'
import { calibrate, type VramSample } from '../src/shared/calibration'
import { comboConfig } from '../src/shared/benchmark'
import { moeCacheExtraArg, specTypeExtraArg } from '../src/shared/engineOptions'
import { buildServerArgs } from '../src/main/engine/args'
import { checkDecensorFile, EngineOptions, engineOptionsFor, moeCacheForEstimate, parseEngineHelp, toOptionSupport, type EngineSupport } from '../src/main/engine/engineOptions'
import { addMoeCache, estimateMemory } from '../src/main/models/estimate'
import { applyRemoteLoadPatch, parseRemoteLoadPatch, remoteLoadView } from '../src/main/server/helpers'
import { buildRemoteArgs } from '../src/main/remote/remoteArgs'
import { parseLoadConfig } from '../src/main/settings/schema'
import { decensorState, moeCacheAdvice, moeCacheKeepState, moeCacheState, moeCacheToast, ngramSuffixState } from '../src/renderer/src/lib/engineOptions'
import { baseSummary } from '../src/renderer/src/lib/bench'

const FORK_HELP = `----- common params -----

-h,    --help, --usage                  print usage and exit
--spec-type [none|ngram-cache|ngram-simple|ngram-map-k|ngram-mod|ngram-suffix|draft-simple|draft-mtp|draft-eagle3]
                                        speculative decoding type; a comma separated list
                                        (default: none)
--spec-ngram-suffix-n N                 length of the suffix to look for
--moe-cache-fit                         size the MoE expert cache from free memory
--moe-cache-cpu-share N                 share of the cache kept on the CPU
--endpoint-moe-cache                    enable the /moe-cache endpoint
--moe-cache-file FNAME                  file that keeps which experts the MoE cache holds
--decensor [auto|off|pull[:FAMILY]|hf:REPO:FILE|PATH.gguf]
                                        remove the refusal direction at run time
--decensor-strength SCALE               how much to remove (default: 1.0)
--threads N                             number of threads
`
const OLD_HELP = `-h,    --help, --usage    print usage and exit
--spec-type [none|ngram-cache|ngram-simple|draft-simple|draft-mtp]
                                        speculative decoding type
--spec-ngram-suffix-n N                 length of the suffix (an option of some builds, not a type)
--threads N                             number of threads
`

const moeModel: ModelEntry = {
  id: 'Q/moe.gguf',
  name: 'moe',
  folder: 'Q',
  path: 'C:\\LLM\\Q\\moe.gguf',
  files: ['C:\\LLM\\Q\\moe.gguf'],
  sizeBytes: 20e9,
  info: { architecture: 'qwen3moe', blockCount: 40, headCountKv: 4, keyLength: 128, valueLength: 128, expertCount: 128, expertBytesByLayer: Array(40).fill(0.4e9), hasChatTemplate: true },
  modifiedAt: 0
}
const dense: ModelEntry = { ...moeModel, id: 'Q/dense.gguf', info: { architecture: 'llama', blockCount: 32, headCountKv: 8, keyLength: 128, valueLength: 128, hasChatTemplate: true } }
const withDraft: ModelEntry = { ...moeModel, draft: { path: 'C:\\LLM\\Q\\mtp.gguf', sizeBytes: 2e8, kind: 'mtp' } }
const cfg = (over: Partial<LoadConfig> = {}): LoadConfig => ({ ...DEFAULT_LOAD_CONFIG, ...over })
const yes: EngineSupport = { moeCache: 'yes', moeCacheFile: 'yes', ngramSuffix: 'yes', decensor: 'yes' }
/** A build of the fork from before the cache could be remembered. */
const FORK_HELP_NO_FILE = FORK_HELP.replace(/^--moe-cache-file .*\n/m, '')
const args = (model: ModelEntry, config: Partial<LoadConfig>, engineOptions?: { moeCache: boolean; ngramSuffix: boolean }): string[] =>
  buildServerArgs({ model, config: cfg(config), port: 1, alias: 'm', engineOptions })

describe('the help text of a build', () => {
  it('knows the fork by its three cache options and ngram-suffix as a --spec-type value', () => {
    expect(parseEngineHelp(FORK_HELP)).toEqual({ moeCache: 'yes', moeCacheFile: 'yes', ngramSuffix: 'yes', decensor: 'yes' })
    expect(parseEngineHelp(FORK_HELP_NO_FILE)).toEqual({ moeCache: 'yes', moeCacheFile: 'no', ngramSuffix: 'yes', decensor: 'yes' })
    // The file is written through the cache's endpoint: without the cache the option is no use.
    expect(parseEngineHelp(`${OLD_HELP}--moe-cache-file FNAME\n`).moeCacheFile).toBe('no')
  })

  it('says no to an older build, and does not take --spec-ngram-suffix-n for the type', () => {
    expect(parseEngineHelp(OLD_HELP)).toEqual({ moeCache: 'no', moeCacheFile: 'no', ngramSuffix: 'no', decensor: 'no' })
    expect(parseEngineHelp('--spec-ngram-suffix-n N')).toEqual({ moeCache: 'no', moeCacheFile: 'no', ngramSuffix: 'no', decensor: 'no' })
  })

  it('needs every cache flag, exactly', () => {
    for (const flag of ['--moe-cache-fit', '--moe-cache-cpu-share', '--endpoint-moe-cache']) {
      expect(parseEngineHelp(FORK_HELP.split(flag).join(`${flag}-x`)).moeCache).toBe('no')
      expect(parseEngineHelp(FORK_HELP.split(flag).join('--other')).moeCache).toBe('no')
    }
  })

  it('reads the spec-type help only up to the next option', () => {
    const elsewhere = OLD_HELP.replace('--threads N', '--threads N   (also ngram-suffix)')
    expect(parseEngineHelp(elsewhere).ngramSuffix).toBe('no')
  })
})

describe('EngineOptions.support', () => {
  const exe = join(mkdtempSync(join(tmpdir(), 'rulz-eo-')), 'llama-server.exe')
  writeFileSync(exe, 'x')

  it('asks a build once, with --help, and remembers the answer', async () => {
    const capture = vi.fn(async (_exe: string, _args: string[]) => ({ code: 0, output: FORK_HELP }))
    const eo = new EngineOptions({ capture })
    expect(eo.known()).toBeNull()
    expect(await Promise.all([eo.support(exe), eo.support(exe)])).toEqual([yes, yes])
    expect(await eo.support(exe)).toEqual(yes)
    expect(capture).toHaveBeenCalledTimes(1)
    expect(capture.mock.calls[0].slice(0, 2)).toEqual([exe, ['--help']])
    expect(eo.known()).toEqual(yes)
  })

  it('asks again after a failed try only once ten minutes are over', async () => {
    vi.useFakeTimers()
    try {
      const capture = vi.fn(async () => ({ code: null as number | null, output: '[timed out]' }))
      const eo = new EngineOptions({ capture })
      expect(await eo.support(exe)).toEqual({ moeCache: 'failed', moeCacheFile: 'failed', ngramSuffix: 'failed', decensor: 'failed' })
      await eo.support(exe)
      expect(capture).toHaveBeenCalledTimes(1)
      vi.setSystemTime(Date.now() + 10 * 60_000 + 1)
      await eo.support(exe)
      expect(capture).toHaveBeenCalledTimes(2)
    } finally {
      vi.useRealTimers()
    }
  })

  it('answers failed for a missing file or a capture that throws, and never rejects', async () => {
    const eo = new EngineOptions({ capture: async () => Promise.reject(new Error('boom')) })
    expect((await eo.support(exe)).moeCache).toBe('failed')
    expect((await new EngineOptions().support(join(tmpdir(), 'rulz-no-such-dir', 'x.exe'))).ngramSuffix).toBe('failed')
  })

  it('shows a failed ask to the form as unknown', () => {
    expect(toOptionSupport({ moeCache: 'failed', moeCacheFile: 'failed', ngramSuffix: 'no', decensor: 'no' })).toEqual({ moeCache: 'unknown', moeCacheFile: 'unknown', ngramSuffix: 'no', decensor: 'no' })
    expect(toOptionSupport(null)).toEqual({ moeCache: 'unknown', moeCacheFile: 'unknown', ngramSuffix: 'unknown', decensor: 'unknown' })
  })
})

describe('extra arguments that decide instead', () => {
  it('finds the flags of the cache and the expert offload in every spelling', () => {
    for (const a of ['--cpu-moe', '-cmoe', '--n-cpu-moe 12', '-ncmoe 3', '--n-cpu-moe=12', '--n_cpu_moe 4', '--moe-cache-fit', '--moe_cache_cpu_share 0', '--moe-cache-split=1,2']) {
      expect(moeCacheExtraArg(`-v ${a}`), a).not.toBeNull()
    }
    expect(moeCacheExtraArg('--override-tensor "exps=CPU" -v')).toBeNull()
    expect(moeCacheExtraArg('--endpoint-moe-cache')).toBeNull()
  })

  it('finds --spec-type however it is written', () => {
    expect(specTypeExtraArg('--spec-type ngram-mod')).toBe('--spec-type')
    expect(specTypeExtraArg('--spec_type=draft-mtp')).toBe('--spec-type')
    expect(specTypeExtraArg('--spec-ngram-suffix-n 3 --spec-draft-n-max 4')).toBeNull()
  })
})

describe('moeCacheForEstimate', () => {
  it('follows the build, the caller while the build has not said, and an argument or variable that rules the cache out', () => {
    expect(moeCacheForEstimate(cfg(), yes, {}, 'no')).toBe('yes')
    expect(moeCacheForEstimate(cfg(), { moeCache: 'no', moeCacheFile: 'no', ngramSuffix: 'no', decensor: 'no' }, {}, 'yes')).toBe('no')
    expect(moeCacheForEstimate(cfg(), null, {}, 'yes')).toBe('yes')
    expect(moeCacheForEstimate(cfg(), { moeCache: 'failed', moeCacheFile: 'failed', ngramSuffix: 'failed', decensor: 'failed' }, {}, 'no')).toBe('no')
    expect(moeCacheForEstimate(cfg({ extraArgs: '--cpu-moe' }), yes, {}, 'yes')).toBe('no')
    expect(moeCacheForEstimate(cfg(), yes, { LLAMA_ARG_N_CPU_MOE: '3' }, 'yes')).toBe('no')
  })
})

describe('engineOptionsFor', () => {
  it('gives both options to a MoE model on a build that has them', () => {
    expect(engineOptionsFor(cfg({ moeCache: true, ngramSuffix: true }), moeModel, yes, {})).toEqual({ moeCache: true, moeCacheFile: true, ngramSuffix: true, decensor: 'off', decensorFile: null, decensorStrength: 1, notes: [] })
    expect(engineOptionsFor(cfg(), moeModel, yes, {})).toEqual({ moeCache: false, moeCacheFile: false, ngramSuffix: false, decensor: 'off', decensorFile: null, decensorStrength: 1, notes: [] })
  })

  it('leaves out the cache for a dense model without a word, but still gives the speed-up', () => {
    expect(engineOptionsFor(cfg({ moeCache: true, ngramSuffix: true }), dense, yes, {})).toEqual({ moeCache: false, moeCacheFile: false, ngramSuffix: true, decensor: 'off', decensorFile: null, decensorStrength: 1, notes: [] })
    expect(engineOptionsFor(cfg({ moeCache: true }), { info: null }, yes, {})).toEqual({ moeCache: false, moeCacheFile: false, ngramSuffix: false, decensor: 'off', decensorFile: null, decensorStrength: 1, notes: [] })
  })

  it('says why a wanted option is left out: an old build, a failed ask, no GPU layers', () => {
    const old = engineOptionsFor(cfg({ moeCache: true, ngramSuffix: true }), moeModel, { moeCache: 'no', moeCacheFile: 'no', ngramSuffix: 'no', decensor: 'no' }, {})
    expect(old).toMatchObject({ moeCache: false, ngramSuffix: false })
    expect(old.notes).toHaveLength(2)
    expect(old.notes[0]).toMatch(/^\[option skipped\] Automatic GPU cache: .*does not have it/)
    expect(old.notes[1]).toMatch(/^\[option skipped\] Faster repeated text: /)
    const failed = engineOptionsFor(cfg({ moeCache: true }), moeModel, { moeCache: 'failed', moeCacheFile: 'failed', ngramSuffix: 'failed', decensor: 'failed' }, {})
    expect(failed.notes).toEqual([expect.stringContaining('could not be read')])
    const cpu = engineOptionsFor(cfg({ moeCache: true, gpuLayers: 0 }), moeModel, yes, {})
    expect(cpu).toMatchObject({ moeCache: false, notes: [expect.stringContaining('no layers go to the GPU')] })
    expect(engineOptionsFor(cfg({ moeCache: true, gpuLayers: 20 }), moeModel, yes, {}).moeCache).toBe(true)
  })

  it('lets an extra argument or a LLAMA_ARG variable win, with a log line', () => {
    const extra = engineOptionsFor(cfg({ moeCache: true, ngramSuffix: true, extraArgs: '--cpu-moe --spec-type ngram-mod' }), moeModel, yes, {})
    expect(extra).toMatchObject({ moeCache: false, ngramSuffix: false })
    expect(extra.notes.join('\n')).toMatch(/extra argument --cpu-moe[^\n]*\n.*extra argument --spec-type/)
    const env = engineOptionsFor(cfg({ moeCache: true, ngramSuffix: true }), moeModel, yes, { LLAMA_ARG_N_CPU_MOE: '3', llama_arg_spec_type: 'ngram-mod' })
    expect(env).toMatchObject({ moeCache: false, ngramSuffix: false })
    expect(env.notes.join('\n')).toMatch(/environment variable LLAMA_ARG_N_CPU_MOE[^\n]*\n.*environment variable llama_arg_spec_type/)
    expect(engineOptionsFor(cfg({ moeCache: true }), moeModel, yes, { LLAMA_ARG_MOE_CACHE_FIT: '1' }).moeCache).toBe(false)
    expect(engineOptionsFor(cfg({ moeCache: true, ngramSuffix: true, extraArgs: '-v --threads 4' }), moeModel, yes, { LLAMA_ARG_THREADS: '4' }).notes).toEqual([])
  })
})

describe('remembering the cached experts (0.88.0)', () => {
  const oldFork: EngineSupport = { moeCache: 'yes', moeCacheFile: 'no', ngramSuffix: 'yes', decensor: 'yes' }
  const FILE = 'C:\\Data\\expert-cache\\0123.bin'
  const withFile = (config: Partial<LoadConfig>, engineOptions: { moeCache: boolean; ngramSuffix: boolean }, moeCacheFile: string | null = FILE, fillPlan?: Parameters<typeof buildServerArgs>[0]['fillPlan']): string[] =>
    buildServerArgs({ model: moeModel, config: cfg(config), port: 1, alias: 'm', engineOptions, moeCacheFile, fillPlan })

  it('is on by default and goes with the cache: a load without the cache gets no file and no note', () => {
    expect(DEFAULT_LOAD_CONFIG.moeCacheKeep).toBe(true)
    expect(engineOptionsFor(cfg({ moeCache: true }), moeModel, yes, {})).toEqual({ moeCache: true, moeCacheFile: true, ngramSuffix: false, decensor: 'off', decensorFile: null, decensorStrength: 1, notes: [] })
    expect(engineOptionsFor(cfg({ moeCache: true, moeCacheKeep: false }), moeModel, yes, {})).toEqual({ moeCache: true, moeCacheFile: false, ngramSuffix: false, decensor: 'off', decensorFile: null, decensorStrength: 1, notes: [] })
    for (const c of [cfg(), cfg({ moeCache: true, gpuLayers: 0 }), cfg({ moeCache: true, extraArgs: '--cpu-moe' })]) {
      const plan = engineOptionsFor(c, moeModel, yes, {})
      expect(plan.moeCacheFile).toBe(false)
      expect(plan.notes.join('\n')).not.toMatch(/Remember/)
    }
    expect(engineOptionsFor(cfg({ moeCache: true }), dense, yes, {})).toMatchObject({ moeCacheFile: false, notes: [] })
  })

  it('a build of the fork without the option still gets the cache, with one line that says what is left out', () => {
    const plan = engineOptionsFor(cfg({ moeCache: true }), moeModel, oldFork, {})
    expect(plan).toMatchObject({ moeCache: true, moeCacheFile: false })
    expect(plan.notes).toEqual(['[option skipped] Remember the cached experts: this llama.cpp build does not have it'])
    expect(engineOptionsFor(cfg({ moeCache: true, moeCacheKeep: false }), moeModel, oldFork, {}).notes).toEqual([])
    // A build that could not be asked gets neither, and says so once.
    const failed = engineOptionsFor(cfg({ moeCache: true }), moeModel, { moeCache: 'failed', moeCacheFile: 'failed', ngramSuffix: 'failed', decensor: 'failed' }, {})
    expect(failed).toMatchObject({ moeCache: false, moeCacheFile: false })
    expect(failed.notes).toHaveLength(1)
  })

  it('passes the file right after the cache flags, and only with them', () => {
    const a = withFile({ moeCache: true }, { moeCache: true, ngramSuffix: false })
    expect(a.join(' ')).toContain(`--moe-cache-fit --moe-cache-cpu-share 0 --endpoint-moe-cache --moe-cache-file ${FILE}`)
    expect(a.filter((x) => x === '--moe-cache-file')).toHaveLength(1)
    expect(withFile({ moeCache: true }, { moeCache: true, ngramSuffix: false }, null).join(' ')).not.toContain('--moe-cache-file')
    // The cache was wanted and left out: the saved offload applies and no file is passed.
    const left = withFile({ moeCache: true, cpuMoe: 'all' }, { moeCache: false, ngramSuffix: false })
    expect(left).toContain('--cpu-moe')
    expect(left.join(' ')).not.toMatch(/moe-cache/)
    expect(buildServerArgs({ model: moeModel, config: cfg({ moeCache: true }), port: 1, alias: 'm', moeCacheFile: FILE }).join(' ')).not.toMatch(/moe-cache/)
  })

  it('is kept in the settings, replaced when it has the wrong type, and an old settings file gets it switched on', () => {
    const { moeCacheKeep: _k, ...old } = DEFAULT_LOAD_CONFIG
    expect(parseLoadConfig(old).moeCacheKeep).toBe(true)
    expect(parseLoadConfig({ moeCacheKeep: false }).moeCacheKeep).toBe(false)
    expect(parseLoadConfig({ moeCacheKeep: 'no' }).moeCacheKeep).toBe(true)
    const saved = parseLoadConfig({ moeCache: true, moeCacheKeep: false })
    expect(parseLoadConfig(JSON.parse(JSON.stringify(saved)))).toEqual(saved)
  })

  it('can be set over the API, and a benchmark combination leaves it as it is saved', () => {
    expect(parseRemoteLoadPatch({ moeCacheKeep: false })).toMatchObject({ ok: true, patch: { moeCacheKeep: false } })
    expect(parseRemoteLoadPatch({ moeCacheKeep: 'off' })).toMatchObject({ ok: false })
    expect(applyRemoteLoadPatch(cfg({ moeCache: true }), { moeCacheKeep: false })).toMatchObject({ moeCache: true, moeCacheKeep: false })
    expect(remoteLoadView(cfg({ moeCache: true }), moeModel)).toMatchObject({ moeCacheKeep: true })
    expect(comboConfig(cfg({ moeCache: true, moeCacheKeep: false }), { cpuMoe: 'cache' }).moeCacheKeep).toBe(false)
    expect(comboConfig(cfg({ moeCache: true }), { contextLength: 4096 }).moeCacheKeep).toBe(true)
  })
})

describe('buildServerArgs with the engine options', () => {
  const NONE = { moeCache: false, ngramSuffix: false }

  it('is byte for byte what it was when both options are off or absent', () => {
    for (const m of [moeModel, withDraft, dense]) {
      for (const c of [{}, { cpuMoe: 'all' as const }, { cpuMoe: 7, extraArgs: '--spec-type ngram-mod' }, { moeCache: true, ngramSuffix: true }]) {
        expect(args(m, c, NONE)).toEqual(args(m, c))
      }
    }
    expect(args(withDraft, {})).toContain('draft-mtp')
    expect(args(moeModel, { cpuMoe: 'all' })).toContain('--cpu-moe')
    expect(args(moeModel, {}).join(' ')).not.toMatch(/moe-cache|ngram/)
  })

  it('passes the cache flags and no offload flag', () => {
    const a = args(moeModel, { moeCache: true, cpuMoe: 'all' }, { moeCache: true, ngramSuffix: false })
    expect(a.join(' ')).toContain('--moe-cache-fit --moe-cache-cpu-share 0 --endpoint-moe-cache')
    expect(a).not.toContain('--cpu-moe')
    expect(a).not.toContain('--n-cpu-moe')
    expect(args(moeModel, { cpuMoe: 5 }, { moeCache: true, ngramSuffix: false })).not.toContain('--n-cpu-moe')
  })

  it('applies the saved offload when the cache was wanted but left out', () => {
    expect(args(moeModel, { moeCache: true, cpuMoe: 'all' }, NONE)).toContain('--cpu-moe')
    expect(args(moeModel, { moeCache: true, cpuMoe: 4 }, NONE).join(' ')).toContain('--n-cpu-moe 4')
    expect(args(moeModel, { moeCache: true }).join(' ')).not.toMatch(/moe-cache/)
  })

  it('passes ngram-suffix alone, or after the draft type in one list', () => {
    const alone = args(moeModel, { ngramSuffix: true }, { moeCache: false, ngramSuffix: true })
    expect(alone.filter((x) => x === '--spec-type')).toHaveLength(1)
    expect(alone[alone.indexOf('--spec-type') + 1]).toBe('ngram-suffix')
    const both = args(withDraft, { ngramSuffix: true }, { moeCache: false, ngramSuffix: true })
    expect(both.filter((x) => x === '--spec-type')).toHaveLength(1)
    expect(both[both.indexOf('--spec-type') + 1]).toBe('draft-mtp,ngram-suffix')
    expect(both).toContain('--spec-draft-model')
    // A draft switched off leaves just the speed-up.
    const noDraft = args(withDraft, { useDraft: false, ngramSuffix: true }, { moeCache: false, ngramSuffix: true })
    expect(noDraft[noDraft.indexOf('--spec-type') + 1]).toBe('ngram-suffix')
    expect(noDraft).not.toContain('--spec-draft-model')
  })
})

describe('rentals', () => {
  it('never get the options, whatever the settings say', () => {
    const a = buildRemoteArgs({
      model: withDraft,
      config: cfg({ moeCache: true, ngramSuffix: true, cpuMoe: 'off' }),
      port: 8080,
      alias: 'm',
      paths: { main: '/models/moe.gguf', draft: '/models/mtp.gguf', adapters: [] },
      draft: withDraft.draft
    })
    expect(a.join(' ')).not.toMatch(/moe-cache|ngram/)
    expect(a[a.indexOf('--spec-type') + 1]).toBe('draft-mtp')
    expect(a.filter((x) => x === '--spec-type')).toHaveLength(1)
  })
})

describe('the settings that carry the options', () => {
  it('both are off by default, and an old settings file keeps loading', () => {
    expect(DEFAULT_LOAD_CONFIG.moeCache).toBe(false)
    expect(DEFAULT_LOAD_CONFIG.ngramSuffix).toBe(false)
    const { moeCache: _a, ngramSuffix: _b, ...old } = DEFAULT_LOAD_CONFIG
    const parsed = parseLoadConfig({ ...old, cpuMoe: 'all' })
    expect(parsed).toMatchObject({ moeCache: false, ngramSuffix: false, cpuMoe: 'all' })
    expect(parseLoadConfig({ moeCache: true, ngramSuffix: true })).toMatchObject({ moeCache: true, ngramSuffix: true })
  })

  it('replaces a value of the wrong type and survives a round trip', () => {
    expect(parseLoadConfig({ moeCache: 'yes', ngramSuffix: 1 })).toMatchObject({ moeCache: false, ngramSuffix: false })
    const saved = parseLoadConfig({ moeCache: true, ngramSuffix: true, cpuMoe: 'off' })
    expect(parseLoadConfig(JSON.parse(JSON.stringify(saved)))).toEqual(saved)
  })

  it('a benchmark combination that varies the MoE offload turns the cache off', () => {
    const base = cfg({ moeCache: true, cpuMoe: 'off' })
    expect(comboConfig(base, { cpuMoe: 'all' })).toMatchObject({ moeCache: false, cpuMoe: 'all' })
    expect(comboConfig(base, { cacheType: 'q8_0' }).moeCache).toBe(true)
    expect(baseSummary(base)).toContain('automatic MoE GPU cache')
    expect(baseSummary(cfg({ ngramSuffix: true }))).toContain('faster repeated text')
    expect(baseSummary(cfg({ decensor: 'auto' }))).toContain('decensor')
    expect(baseSummary(cfg({ decensor: 'auto', decensorStrength: 1.25 }))).toContain('decensor 1.25')
    expect(baseSummary(cfg())).not.toContain('decensor')
  })
})

describe('load settings over the API', () => {
  it('accepts both switches and shows them', () => {
    expect(parseRemoteLoadPatch({ moeCache: true, ngramSuffix: true })).toMatchObject({ ok: true, patch: { moeCache: true, ngramSuffix: true } })
    expect(parseRemoteLoadPatch({ moeCache: 'on' })).toMatchObject({ ok: false })
    expect(remoteLoadView(cfg({ moeCache: true }), moeModel)).toMatchObject({ moeCache: true, ngramSuffix: false })
  })

  it('a client that sets only cpuMoe turns the cache off, one that sets both keeps what it says', () => {
    const on = cfg({ moeCache: true, cpuMoe: 'off' })
    expect(applyRemoteLoadPatch(on, { cpuMoe: 'all' })).toMatchObject({ cpuMoe: 'all', moeCache: false })
    expect(applyRemoteLoadPatch(on, { cpuMoe: 'all', moeCache: true })).toMatchObject({ cpuMoe: 'all', moeCache: true })
    expect(applyRemoteLoadPatch(on, { contextLength: 4096 })).toMatchObject({ moeCache: true })
    expect(applyRemoteLoadPatch(cfg({ cpuMoe: 'all' }), { moeCache: true })).toMatchObject({ cpuMoe: 'all', moeCache: true })
  })
})

describe('the memory estimate with the automatic GPU cache', () => {
  const free = (vram: number) => ({ vramBytes: vram, ramBytes: 128e9, gpus: [{ index: 0, name: 'GPU0', freeBytes: vram, totalBytes: 24e9 }] })
  const base = cfg({ contextLength: 8192, cpuMoe: 'off', moeCache: true })
  const est = (c: LoadConfig, vram: number, support?: 'yes' | 'no' | 'unknown', m = moeModel) => estimateMemory(m, c, free(vram), 0, support)

  it('is the normal estimate, without the flag, when the model fits', () => {
    const e = est(base, 30e9)
    expect(e.verdict).toBe('fits')
    expect(e.moeCache).toBeUndefined()
    expect(e.cpuExpertBytes).toBe(0)
    expect(e).toEqual(est({ ...base, moeCache: false }, 30e9))
  })

  it('keeps the experts in RAM and flags it when the model does not fit', () => {
    const e = est(base, 12e9)
    expect(e.moeCache).toBe(true)
    expect(e.cpuExpertBytes).toBe(16e9)
    expect(e.gpuBytes).toBe(est({ ...base, moeCache: false, cpuMoe: 'all' }, 12e9).gpuBytes)
    expect(e.gpuBytes).toBeLessThan(est({ ...base, moeCache: false }, 12e9).gpuBytes)
    // The saved offload is not used while the cache is on.
    expect(est({ ...base, cpuMoe: 5 }, 12e9)).toEqual(e)
  })

  it('is a normal estimate for what the load leaves out: a dense model, a build without it, no GPU layers', () => {
    expect(est(base, 12e9, 'yes', dense).moeCache).toBeUndefined()
    expect(est(base, 12e9, 'yes', dense)).toEqual(est({ ...base, moeCache: false }, 12e9, 'yes', dense))
    expect(est({ ...base, cpuMoe: 'all' }, 12e9, 'no')).toEqual(est({ ...base, moeCache: false, cpuMoe: 'all' }, 12e9))
    expect(est({ ...base, cpuMoe: 'all' }, 12e9, 'no').moeCache).toBeUndefined()
    expect(est({ ...base, gpuLayers: 0 }, 12e9).moeCache).toBeUndefined()
    // Not asked yet: the preview takes it as supported.
    expect(est(base, 12e9, 'unknown').moeCache).toBe(true)
  })

  it('is never calibrated, and samples of cache runs do not serve other configs', () => {
    const gpus = [{ index: 0, name: 'GPU0', freeBytes: 12e9 }]
    // Fixed GPU layers and context: a measurement counts as exact without a free-memory baseline.
    const base = { ...cfg({ contextLength: 8192, moeCache: true }), gpuLayers: 'all' as const }
    const raw = est(base, 12e9)
    const sample = (config: LoadConfig): VramSample => ({
      modelId: moeModel.id,
      modelSize: moeModel.sizeBytes,
      build: 'b1',
      config,
      gpus: [{ index: 0, name: 'GPU0', peakMiB: 9000 }],
      raw: { gpuBytes: raw.gpuBytes, totalBytes: raw.totalBytes, verdict: 'tight', cpuExpertBytes: 0, perGpu: [{ index: 0, bytes: raw.gpuBytes }] } as VramSample['raw'],
      date: 1,
      promptTokens: 2048
    })
    expect(calibrate(raw, base, moeModel, [sample(base)], gpus, 'b1')).toBe(raw)
    const plain = est({ ...base, moeCache: false, cpuMoe: 'all' }, 12e9)
    const plainCfg = { ...base, moeCache: false, cpuMoe: 'all' as const }
    expect(calibrate(plain, plainCfg, moeModel, [sample(base)], gpus, 'b1')).toBe(plain)
    expect(calibrate(plain, plainCfg, moeModel, [sample(plainCfg)], gpus, 'b1').calibration?.kind).toBe('measured')
    // A run saved before 0.69.0 has no moeCache key at all: it still counts as a run without the cache.
    const { moeCache: _m, ngramSuffix: _n, ...old } = plainCfg
    expect(calibrate(plain, plainCfg, moeModel, [sample(old as LoadConfig)], gpus, 'b1').calibration?.kind).toBe('measured')
    expect(calibrate(plain, { ...plainCfg, ngramSuffix: true }, moeModel, [sample(plainCfg)], gpus, 'b1').calibration?.kind).toBe('measured')
    // Remembering the cached experts changes no memory: a run with the other value, or saved before 0.88.0 without it, still counts.
    expect(calibrate(plain, { ...plainCfg, moeCacheKeep: false }, moeModel, [sample(plainCfg)], gpus, 'b1').calibration?.kind).toBe('measured')
    const { moeCacheKeep: _k, ...before088 } = plainCfg
    expect(calibrate(plain, plainCfg, moeModel, [sample(before088 as LoadConfig)], gpus, 'b1').calibration?.kind).toBe('measured')
  })
})

describe('addMoeCache', () => {
  const per = (index: number, share: number, bytes: number) => ({ index, name: `GPU${index}`, share, bytes, freeBytes: 24e9, totalBytes: 24e9 })
  const MiB = 1024 ** 2
  const base = (perGpu: ReturnType<typeof per>[]): MemoryEstimate =>
    ({ weightsBytes: 1, kvBytes: 0, overheadBytes: 0, gpuBytes: perGpu.reduce((s, g) => s + g.bytes, 0), totalBytes: 100, contextLength: 1, freeVramBytes: 1, freeRamBytes: 1, verdict: 'fits', perGpu, cpuExpertBytes: 0, adapterBytes: 0 }) as MemoryEstimate

  it('puts the whole cache on a single GPU', () => {
    const e = addMoeCache(base([per(1, 1, 5e9)]), 8192 * MiB, null)
    expect(e.perGpu[0].bytes).toBe(5e9 + 8192 * MiB)
    expect(e.gpuBytes).toBe(5e9 + 8192 * MiB)
    expect(e.totalBytes).toBe(100 + 8192 * MiB)
  })

  it('takes the MiB of each device from the log list when there is one, by GPU index', () => {
    const e = addMoeCache(base([per(0, 0.5, 3e9), per(1, 0.5, 3e9)]), 14445 * MiB, [7661, 6784])
    expect(e.perGpu.map((g) => g.bytes)).toEqual([3e9 + 7661 * MiB, 3e9 + 6784 * MiB])
    expect(e.gpuBytes).toBe(6e9 + 14445 * MiB)
    // One GPU of two in use: the list has a zero for the other.
    expect(addMoeCache(base([per(1, 1, 3e9)]), 7661 * MiB, [0, 7661]).perGpu[0].bytes).toBe(3e9 + 7661 * MiB)
  })

  it('spreads it by the estimate shares without a list, and ignores a list that names none of the GPUs', () => {
    const two = base([per(0, 0.75, 3e9), per(1, 0.25, 1e9)])
    expect(addMoeCache(two, 1000 * MiB, null).perGpu.map((g) => g.bytes)).toEqual([3e9 + 750 * MiB, 1e9 + 250 * MiB])
    expect(addMoeCache(two, 1000 * MiB, [0, 0]).perGpu[0].bytes).toBe(3e9 + 750 * MiB)
  })

  it('changes nothing for no cache, and the whole lump when GPUs are unknown', () => {
    const e = base([per(0, 1, 1e9)])
    expect(addMoeCache(e, 0, null)).toBe(e)
    expect(addMoeCache(base([]), 5, null).gpuBytes).toBe(5)
  })
})

describe('what the load form says', () => {
  it('tells the build and the extra arguments apart', () => {
    expect(moeCacheState({ extraArgs: '' }, { moeCache: 'no', moeCacheFile: 'no', ngramSuffix: 'yes', decensor: 'yes' })).toEqual({ missing: true, extraArg: null })
    expect(moeCacheState({ extraArgs: '--cpu-moe' }, { moeCache: 'yes', moeCacheFile: 'yes', ngramSuffix: 'yes', decensor: 'yes' })).toEqual({ missing: false, extraArg: '--cpu-moe' })
    expect(moeCacheState({ extraArgs: '' }, null).missing).toBe(false)
    expect(moeCacheState({ extraArgs: '' }, { moeCache: 'unknown', moeCacheFile: 'unknown', ngramSuffix: 'unknown', decensor: 'unknown' }).missing).toBe(false)
    expect(ngramSuffixState({ extraArgs: '--spec-type ngram-mod' }, { moeCache: 'yes', moeCacheFile: 'yes', ngramSuffix: 'no', decensor: 'no' })).toEqual({ missing: true, extraArg: '--spec-type' })
  })

  it('greys out remembering the cache only on a fork build that has the cache and not the file', () => {
    expect(moeCacheKeepState({ moeCache: 'yes', moeCacheFile: 'no', ngramSuffix: 'yes', decensor: 'yes' }).missing).toBe(true)
    expect(moeCacheKeepState({ moeCache: 'yes', moeCacheFile: 'yes', ngramSuffix: 'yes', decensor: 'yes' }).missing).toBe(false)
    // A build without the cache greys out the cache itself, and a build that could not be asked greys out nothing.
    expect(moeCacheKeepState({ moeCache: 'no', moeCacheFile: 'no', ngramSuffix: 'no', decensor: 'no' }).missing).toBe(false)
    expect(moeCacheKeepState({ moeCache: 'unknown', moeCacheFile: 'unknown', ngramSuffix: 'unknown', decensor: 'unknown' }).missing).toBe(false)
    expect(moeCacheKeepState(null).missing).toBe(false)
  })

  it('has one line of advice, only when something applies', () => {
    const ok = { contextLength: 16384, batchSize: null, ubatchSize: null, gpuLayers: 'auto' as const }
    expect(moeCacheAdvice(ok)).toBe('')
    expect(moeCacheAdvice({ ...ok, contextLength: null })).toMatch(/Context length is Auto/)
    expect(moeCacheAdvice({ ...ok, ubatchSize: 256 })).toMatch(/micro-batch/)
    expect(moeCacheAdvice({ ...ok, gpuLayers: 30 })).toMatch(/layer count/)
    expect(moeCacheAdvice({ ...ok, gpuLayers: 'all' })).toBe('')
  })

  it('tells how much was freed, that replies are slower, and why a restore was refused', () => {
    const r = (ok: boolean, state: 'active' | 'released') => ({ ok, moeCache: { state, configuredMiB: 7680, reclaimedMiB: 7680 } })
    expect(moeCacheToast('release', 'qwen', r(true, 'released'))).toEqual({ ok: true, text: expect.stringMatching(/Freed 7\.5 GB of VRAM from qwen\..*slower until you take it back/) })
    expect(moeCacheToast('restore', 'qwen', r(true, 'active')).ok).toBe(true)
    const refused = moeCacheToast('restore', 'qwen', { ...r(false, 'released'), error: 'x' })
    expect(refused.ok).toBe(false)
    expect(refused.text).toMatch(/still in use by another program.*Try again/)
    expect(moeCacheToast('release', 'qwen', { ...r(false, 'active'), error: 'It did not answer.' })).toEqual({ ok: false, text: 'It did not answer.' })
  })
})

describe('the decensor (fork only)', () => {
  const on = (over: Partial<LoadConfig> = {}): LoadConfig => cfg({ decensor: 'auto', ...over })
  const plan = (over: Partial<LoadConfig>, support: EngineSupport = yes, env: NodeJS.ProcessEnv = {}) => engineOptionsFor(on(over), dense, support, env)

  it('reads both flags from the help, exactly', () => {
    expect(parseEngineHelp(FORK_HELP).decensor).toBe('yes')
    expect(parseEngineHelp(OLD_HELP).decensor).toBe('no')
    expect(parseEngineHelp('--decensor [auto|off]').decensor).toBe('no')
    expect(parseEngineHelp('--decensor-strength SCALE').decensor).toBe('no')
    expect(parseEngineHelp(FORK_HELP.split('--decensor-strength').join('--decensor-strengthen')).decensor).toBe('no')
  })

  it('is off by default and for old saved settings', () => {
    expect(DEFAULT_LOAD_CONFIG).toMatchObject({ decensor: 'off', decensorFile: null, decensorStrength: 1 })
    const { decensor: _a, decensorFile: _b, decensorStrength: _c, ...old } = DEFAULT_LOAD_CONFIG
    expect(parseLoadConfig(old)).toMatchObject({ decensor: 'off', decensorFile: null, decensorStrength: 1 })
    expect(parseLoadConfig({ decensor: 'auto', decensorStrength: 1.5 })).toMatchObject({ decensor: 'auto', decensorStrength: 1.5 })
    expect(parseLoadConfig({ decensor: 'file', decensorFile: 'C:\\m\\map.gguf' })).toMatchObject({ decensor: 'file', decensorFile: 'C:\\m\\map.gguf' })
    expect(parseLoadConfig({ decensor: 'yes', decensorStrength: 9, decensorFile: 5 })).toMatchObject({ decensor: 'off', decensorStrength: 1, decensorFile: null })
    expect(parseLoadConfig({ decensorStrength: 0 }).decensorStrength).toBe(1)
  })

  it('is part of the plan on a build that has it', () => {
    expect(plan({})).toMatchObject({ decensor: 'auto', decensorFile: null, decensorStrength: 1, notes: [] })
    expect(plan({ decensor: 'file', decensorFile: ' C:\\m\\map.GGUF ', decensorStrength: 0.5 })).toMatchObject({ decensor: 'file', decensorFile: 'C:\\m\\map.GGUF', decensorStrength: 0.5, notes: [] })
    expect(engineOptionsFor(cfg(), dense, yes, {})).toMatchObject({ decensor: 'off', notes: [] })
  })

  it('is skipped, with a log line, on an old build or a failed ask', () => {
    const old = plan({}, { ...yes, decensor: 'no' })
    expect(old.decensor).toBe('off')
    expect(old.notes).toEqual([expect.stringMatching(/^\[option skipped\] Decensor: .*does not have it/)])
    const failed = plan({}, { ...yes, decensor: 'failed' })
    expect(failed.decensor).toBe('off')
    expect(failed.notes).toEqual([expect.stringContaining('could not be read')])
  })

  it('is skipped when an extra argument or a variable sets or blocks it', () => {
    for (const flag of ['--decensor', '--auto-decensor', '--decensor-strength', '--control-vector', '--control-vector-scaled']) {
      const p = plan({ extraArgs: `${flag} x` })
      expect(p.decensor).toBe('off')
      expect(p.notes).toEqual([expect.stringContaining(`extra argument ${flag}`)])
    }
    const env = plan({}, yes, { LLAMA_ARG_DECENSOR: 'auto' })
    expect(env.decensor).toBe('off')
    expect(env.notes).toEqual([expect.stringContaining('environment variable LLAMA_ARG_DECENSOR')])
    expect(plan({ extraArgs: '-v --threads 4' }).decensor).toBe('auto')
  })

  it('is skipped for a map file that is not chosen or is not a .gguf', () => {
    for (const decensorFile of [null, '', '  ']) {
      const p = plan({ decensor: 'file', decensorFile })
      expect(p.decensor).toBe('off')
      expect(p.notes).toEqual([expect.stringContaining('no map file is chosen')])
    }
    expect(plan({ decensor: 'file', decensorFile: 'C:\\m\\map.bin' }).notes).toEqual([expect.stringContaining('not a .gguf')])
  })

  it('turns a map file that is missing off at load time, and keeps one that is there', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'rulz-dec-'))
    const map = join(dir, 'map.gguf')
    writeFileSync(map, 'x')
    const kept = await checkDecensorFile(plan({ decensor: 'file', decensorFile: map }))
    expect(kept).toMatchObject({ decensor: 'file', decensorFile: map, notes: [] })
    const gone = await checkDecensorFile(plan({ decensor: 'file', decensorFile: join(dir, 'nope.gguf') }))
    expect(gone).toMatchObject({ decensor: 'off', decensorFile: null })
    expect(gone.notes).toEqual([expect.stringMatching(/^\[option skipped\] Decensor: .*not found/)])
    expect(await checkDecensorFile(plan({}))).toMatchObject({ decensor: 'auto' })
  })

  it('passes --decensor auto, or the map path, and the strength only when it is not 1', () => {
    const a = args(dense, {}, { moeCache: false, ngramSuffix: false, decensor: 'auto', decensorStrength: 1 } as never)
    expect(a).toContain('--decensor')
    expect(a[a.indexOf('--decensor') + 1]).toBe('auto')
    expect(a).not.toContain('--decensor-strength')
    const f = args(dense, {}, { moeCache: false, ngramSuffix: false, decensor: 'file', decensorFile: 'C:\\m\\map.gguf', decensorStrength: 0.75 } as never)
    expect(f[f.indexOf('--decensor') + 1]).toBe('C:\\m\\map.gguf')
    expect(f[f.indexOf('--decensor-strength') + 1]).toBe('0.75')
    const joined = [...a, ...f].join(' ')
    expect(joined).not.toContain('--decensor-repo')
    expect(joined).not.toContain('pull')
  })

  it('passes nothing when the plan has it off, and nothing without a plan (rentals)', () => {
    expect(args(dense, { decensor: 'auto', decensorStrength: 1.5 }, { moeCache: false, ngramSuffix: false, decensor: 'off', decensorFile: null, decensorStrength: 1.5 } as never).join(' ')).not.toContain('decensor')
    expect(args(dense, { decensor: 'auto', decensorStrength: 1.5 }).join(' ')).not.toContain('decensor')
  })

  it('is told to the form, which shows a build without it', () => {
    expect(toOptionSupport(yes)).toMatchObject({ decensor: 'yes' })
    expect(toOptionSupport({ ...yes, decensor: 'failed' })).toMatchObject({ decensor: 'unknown' })
    expect(toOptionSupport(null).decensor).toBe('unknown')
    expect(decensorState({ extraArgs: '' }, { ...toOptionSupport(yes), decensor: 'no' })).toEqual({ missing: true, extraArg: null })
    expect(decensorState({ extraArgs: '--control-vector v.gguf' }, toOptionSupport(yes))).toEqual({ missing: false, extraArg: '--control-vector' })
    expect(decensorState({ extraArgs: '' }, null).missing).toBe(false)
  })

  it('goes through the API settings, without a file path', () => {
    expect(parseRemoteLoadPatch({ decensor: 'auto', decensorStrength: 1.25 })).toMatchObject({ ok: true, patch: { decensor: 'auto', decensorStrength: 1.25 } })
    expect(parseRemoteLoadPatch({ decensor: 'on' })).toMatchObject({ ok: false })
    expect(parseRemoteLoadPatch({ decensorStrength: 3 })).toMatchObject({ ok: false })
    expect(parseRemoteLoadPatch({ decensorFile: 'C:\\x.gguf' })).toMatchObject({ ok: false })
    expect(remoteLoadView(cfg(), moeModel)).toMatchObject({ decensor: 'off', decensorStrength: 1 })
  })
})
