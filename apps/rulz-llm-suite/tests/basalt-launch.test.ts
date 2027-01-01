// The command line of a Basalt server and the reason a start failed (src/main/basalt/launch.ts). The option names and
// their limits are those of data/flags.toml and serve/server.py in Basalt v0.11.0; the error lines were taken from it too.
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { BasaltLoad, LoadConfig, ModelEntry, ModelSampling } from '@shared/types'
import { parseDoctor } from '../src/main/basalt/doctor'
import { basaltCards, basaltFailure, buildBasaltArgs, loadForTasks, type BasaltArgsInput } from '../src/main/basalt/launch'
import { BASALT_ADAPTER_ARCHS } from '../src/shared/basalt'
import { buildServerArgs } from '../src/main/engine/args'

/** The options of v0.11.0 this file can pass. `--adapter` is not among them. */
const V11 = new Set([
  'model', 'alias', 'host', 'port', 'gpu', 'gpu-mode', 'max-context', 'kv', 'max-running', 'spec', 'drafter', 'vision', 'vram-reserve-mib', 'ram-reserve-mib', 'resident-budget-gib',
  'conversation-cache-mib', 'health-loading', 'fit-max-tokens', 'more-samplers', 'gbnf-grammar', 'totals-file', 'image-remote-only', 'reasoning-effort', 'reasoning-budget-tokens', 'temperature', 'top-k',
  'top-p', 'min-p', 'repetition-penalty', 'presence-penalty', 'xtc-probability', 'xtc-threshold', 'seed', 'suffix-draft'
])
/** The owner's PC: the older card has the lower number. */
const GPUS = [
  { index: 0, name: 'NVIDIA GeForce RTX 4060 Ti', arch: '8.9', vramMiB: 16380, main: false },
  { index: 1, name: 'NVIDIA GeForce RTX 5060 Ti', arch: '12.0', vramMiB: 16311, main: true }
]
const PACK = join('models', 'Qwen4 Flash.basalt')
const model = (architecture = 'qwen4exp', over: Partial<NonNullable<ModelEntry['basalt']>> = {}): ModelEntry =>
  ({
    id: 'a',
    name: 'Qwen4 Flash',
    path: PACK,
    engine: 'basalt',
    basalt: { expertBytes: 1, visionBytes: 1, drafterBytes: 1, drafters: ['dmtp', 'mtp'], vision: true, parts: 1, ...over },
    info: { architecture, contextLength: 262144 }
  }) as unknown as ModelEntry
type Change = Partial<Omit<LoadConfig, 'basalt' | 'sampling'>> & { basalt?: Partial<BasaltLoad>; sampling?: Partial<ModelSampling> }
const config = ({ basalt, sampling, ...rest }: Change = {}): LoadConfig => ({
  ...DEFAULT_LOAD_CONFIG,
  ...rest,
  basalt: { ...DEFAULT_LOAD_CONFIG.basalt, ...basalt },
  sampling: { ...DEFAULT_LOAD_CONFIG.sampling, ...sampling }
})
const build = (change: Change = {}, over: Partial<BasaltArgsInput> = {}) =>
  buildBasaltArgs({ launch: { flags: V11, gpus: GPUS, version: '0.11.0' }, model: model(), config: config(change), port: 4711, alias: 'Qwen4 Flash', contextLength: 32768, ...over })
/** The value after an option; undefined when it is not passed. */
const valueOf = (args: string[], flag: string): string | undefined => (args.includes(`--${flag}`) ? args[args.indexOf(`--${flag}`) + 1] : undefined)

describe('the command line of a Basalt server', () => {
  it('with default settings: this PC only, the first card Basalt can use, and what the app counts on', () => {
    const { args, notes } = build()
    expect(args.slice(0, 11)).toEqual(['serve', '--model', PACK, '--alias', 'Qwen4 Flash', '--host', '127.0.0.1', '--port', '4711', '--gpu', '1'])
    expect(args).not.toContain('--gpu-mode')
    expect(valueOf(args, 'max-context')).toBe('32768')
    expect(valueOf(args, 'kv')).toBe('int8')
    expect(valueOf(args, 'vision')).toBe('dynamic')
    expect(valueOf(args, 'health-loading')).toBe('503')
    expect(valueOf(args, 'more-samplers')).toBe('on')
    expect(valueOf(args, 'gbnf-grammar')).toBe('on')
    expect(valueOf(args, 'totals-file')).toBe('none')
    expect(args).toContain('--fit-max-tokens')
    // What is not set is left to Basalt.
    for (const flag of ['max-running', 'spec', 'drafter', 'vram-reserve-mib', 'ram-reserve-mib', 'resident-budget-gib', 'conversation-cache-mib', 'reasoning-effort', 'seed', 'temperature']) {
      expect(args).not.toContain(`--${flag}`)
    }
    expect(notes).toEqual([])
  })

  it('leaves out what this version does not have, and says so; an unread option table passes everything', () => {
    const old = new Set([...V11].filter((f) => f !== 'totals-file' && f !== 'fit-max-tokens'))
    const { args, notes } = build({}, { launch: { flags: old, gpus: GPUS, version: '0.9.0' } })
    expect(args).not.toContain('--totals-file')
    expect(args).not.toContain('none')
    expect(args).not.toContain('--fit-max-tokens')
    expect(notes).toEqual(['[option skipped] --fit-max-tokens: Basalt 0.9.0 does not have it', '[option skipped] --totals-file: Basalt 0.9.0 does not have it'])
    expect(build({}, { launch: { flags: null, gpus: GPUS, version: null } }).args).toEqual(build().args)
  })

  it('requests can never make it read files or web pages, and nothing starts without that', () => {
    const { args } = build({ extraArgs: '--suffix-draft on' })
    expect(args.filter((a) => a === '--image-remote-only')).toHaveLength(1)
    // With a value after it, it would no longer be on.
    expect(args[args.indexOf('--image-remote-only') + 1]).toMatch(/^--/)
    expect(build({}, { launch: { flags: null, gpus: GPUS, version: null } }).args).toContain('--image-remote-only')
    const old = { flags: new Set([...V11].filter((f) => f !== 'image-remote-only')), gpus: GPUS, version: '0.2.0' }
    expect(() => build({}, { launch: old })).toThrow('Basalt 0.2.0 is too old: requests could read files of this PC through it. Update Basalt, then load the model again.')
    for (const extraArgs of ['--image-remote-only=false', '--image-remote-only false', '--no-image-remote-only', '--no-image-remote-only=true']) {
      expect(() => build({ extraArgs }), extraArgs).toThrow('The app always starts Basalt with --image-remote-only, so that nobody can read files of this PC through the API server. It cannot be changed.')
    }
  })

  it('several cards come with their mode, one card never does', () => {
    expect(valueOf(build({ basalt: { moreGpus: [0], gpuMode: 'split' } }).args, 'gpu')).toBe('1,0')
    expect(valueOf(build({ basalt: { moreGpus: [0], gpuMode: 'split' } }).args, 'gpu-mode')).toBe('split')
    // The main card is no helper of its own, and a card that is not there is left out.
    const one = build({ basalt: { moreGpus: [1, 7], gpuMode: 'peer' } })
    expect(valueOf(one.args, 'gpu')).toBe('1')
    expect(one.args).not.toContain('--gpu-mode')
    expect(one.notes).toEqual(['[option skipped] GPU7 as a helper: it is not there'])
  })

  it('refuses a main card Basalt cannot run on, and names one that it can', () => {
    expect(() => build({ basalt: { gpu: 0 } })).toThrow(/GPU0 \(NVIDIA GeForce RTX 4060 Ti\) cannot be the main GPU.*Choose GPU1 \(NVIDIA GeForce RTX 5060 Ti\)/)
    expect(() => build({ basalt: { gpu: 5 } })).toThrow('GPU5, the main GPU in the load settings, is not there.')
    expect(() => basaltCards([GPUS[0]], config())).toThrow('Basalt found no GPU it can run on.')
    expect(basaltCards(GPUS, config({ basalt: { gpu: 1, moreGpus: [0] } }))).toEqual({ main: 1, more: [0], notes: [] })
  })

  it('the drafter: off, a chosen one the pack has, and its window', () => {
    expect(valueOf(build({ basalt: { drafter: 'off', draftWindow: 8 } }).args, 'spec')).toBe('0')
    const chosen = build({ basalt: { drafter: 'mtp', draftWindow: 8 } })
    expect(valueOf(chosen.args, 'drafter')).toBe('mtp')
    expect(valueOf(chosen.args, 'spec')).toBe('8')
    const missing = build({ basalt: { drafter: 'dflash2' } })
    expect(missing.args).not.toContain('--drafter')
    expect(missing.notes[0]).toContain('[option skipped] Drafter DFlash2')
    // Only this architecture has the option: elsewhere it would stop the start.
    expect(build({ basalt: { drafter: 'mtp' } }, { model: model('qwen35moe') }).args).not.toContain('--drafter')
  })

  it('faster repeated text: Basalt has it on, so only turning it off is passed, and only to a model that has it', () => {
    expect(build().args).not.toContain('--suffix-draft')
    const off = build({ basalt: { suffixDraft: false } })
    expect(valueOf(off.args, 'suffix-draft')).toBe('0')
    expect(off.notes).toEqual([])
    // It sits beside the drafter's own settings, which stay as they are.
    const both = build({ basalt: { suffixDraft: false, drafter: 'mtp', draftWindow: 8 } })
    expect([valueOf(both.args, 'drafter'), valueOf(both.args, 'spec'), valueOf(both.args, 'suffix-draft')]).toEqual(['mtp', '8', '0'])
    // With drafting off nothing drafts, so there is nothing to turn off.
    const noDraft = build({ basalt: { suffixDraft: false, drafter: 'off' } })
    expect(noDraft.args).not.toContain('--suffix-draft')
    expect(valueOf(noDraft.args, 'spec')).toBe('0')
    // GLM, Mistral 5 Nano and Muse Glimmer 1.5 refuse the option: they have no prompt lookup.
    for (const arch of ['glm5next', 'mistral5', 'museglimmer']) {
      const none = build({ basalt: { suffixDraft: false } }, { model: model(arch) })
      expect(none.args).not.toContain('--suffix-draft')
      expect(none.notes.filter((n) => n.includes('repeated'))).toEqual([])
    }
    expect(valueOf(build({ basalt: { suffixDraft: false } }, { model: model('qwen35moe') }).args, 'suffix-draft')).toBe('0')
  })

  it('faster repeated text: the extra arguments decide when they name it, and an older Basalt says it cannot', () => {
    const extra = build({ basalt: { suffixDraft: false }, extraArgs: '--suffix-draft 5' })
    expect(extra.args.filter((a) => a === '--suffix-draft')).toHaveLength(1)
    expect(valueOf(extra.args, 'suffix-draft')).toBe('5')
    expect(extra.notes).toEqual(['[option skipped] Faster repeated text: the extra argument --suffix-draft decides'])
    const old = { flags: new Set([...V11].filter((f) => f !== 'suffix-draft')), gpus: GPUS, version: '0.3.0' }
    const tooOld = build({ basalt: { suffixDraft: false } }, { launch: old })
    expect(tooOld.args).not.toContain('--suffix-draft')
    expect(tooOld.notes).toEqual(['[option skipped] Faster repeated text: Basalt 0.3.0 cannot turn it off'])
  })

  it('the image encoder: beside the engine where the model can, inside it where it must', () => {
    expect(valueOf(build({ basalt: { vision: 'gpu' } }).args, 'vision')).toBe('1')
    expect(valueOf(build({ basalt: { vision: 'cpu' } }).args, 'vision')).toBe('cpu')
    expect(valueOf(build({ basalt: { vision: 'off' } }).args, 'vision')).toBe('off')
    const inside = build({ basalt: { vision: 'cpu' } }, { model: model('gemma4') })
    expect(valueOf(inside.args, 'vision')).toBe('dynamic')
    expect(inside.notes[0]).toContain('[option skipped] Image encoder on the CPU')
    expect(build({}, { model: model('qwen4exp', { vision: false }) }).args).not.toContain('--vision')
  })

  it('an image encoder that always stays on the GPU gets the number nvidia-smi has for the card', () => {
    // The app lists the 5060 Ti first, nvidia-smi the 4060 Ti.
    const doctor = (ids: unknown[]) =>
      parseDoctor(JSON.stringify({ checks: [], gpus: ids.map((index, i) => ({ index, name: i ? 'NVIDIA GeForce RTX 4060 Ti' : 'NVIDIA GeForce RTX 5060 Ti', arch: i ? '8.9' : '12.0', vram_mib: 16311 })) }))!.gpus
    const gpus = doctor([1, 0])
    expect(gpus).toMatchObject([{ index: 0, smi: 1, main: true }, { index: 1, smi: 0, main: false }])
    const { args } = build({ basalt: { vision: 'gpu', moreGpus: [1] } }, { launch: { flags: V11, gpus, version: '0.11.0' } })
    // --gpu goes by the order the app gives CUDA.
    expect(valueOf(args, 'gpu')).toBe('0,1')
    expect(valueOf(args, 'vision')).toBe('1')
    // A report without usable numbers: the app's own is the best there is.
    for (const ids of [[undefined, undefined], [-1, '0'], [1.5, null]]) {
      const without = doctor(ids)
      expect(without.some((g) => 'smi' in g)).toBe(false)
      expect(valueOf(build({ basalt: { vision: 'gpu' } }, { launch: { flags: V11, gpus: without, version: '0.11.0' } }).args, 'vision')).toBe('0')
    }
  })

  it('memory, parallel requests and the seed', () => {
    const { args } = build({ parallel: 3, seed: 42, basalt: { vramReserveMiB: 900, ramReserveMiB: 4096, expertRamGiB: 24.5, conversationCacheMiB: 2048 } })
    expect(valueOf(args, 'max-running')).toBe('3')
    expect(valueOf(args, 'seed')).toBe('42')
    expect(valueOf(args, 'vram-reserve-mib')).toBe('900')
    expect(valueOf(args, 'ram-reserve-mib')).toBe('4096')
    expect(valueOf(args, 'resident-budget-gib')).toBe('24.5')
    expect(valueOf(args, 'conversation-cache-mib')).toBe('2048')
    expect(valueOf(build({ parallel: 200 }).args, 'max-running')).toBe('64')
    for (const arch of ['ernie55', 'glm5next', 'glm5-next']) {
      const one = build({ parallel: 3 }, { model: model(arch) })
      expect(one.args).not.toContain('--max-running')
      expect(one.notes[0]).toContain('one request at a time')
    }
  })

  it('thinking: "off" and a budget of 0 both mean none, which is not what 0 means to Basalt', () => {
    expect(valueOf(build({ thinking: 'off', reasoningEffort: 'high', thinkingBudget: 500 }).args, 'reasoning-effort')).toBe('none')
    expect(build({ thinking: 'off', thinkingBudget: 500 }).args).not.toContain('--reasoning-budget-tokens')
    const none = build({ thinkingBudget: 0 }).args
    expect(valueOf(none, 'reasoning-effort')).toBe('none')
    expect(none).not.toContain('--reasoning-budget-tokens')
    const some = build({ reasoningEffort: 'minimal', thinkingBudget: 500 }).args
    expect(valueOf(some, 'reasoning-effort')).toBe('low')
    expect(valueOf(some, 'reasoning-budget-tokens')).toBe('500')
    expect(build({ thinkingBudget: -1 }).args).not.toContain('--reasoning-budget-tokens')
  })

  it("the model's sampling defaults, without values that stop the start", () => {
    const { args, notes } = build({ sampling: { temperature: 0.7, topK: 40, topP: 0.9, minP: 0.05, repeatPenalty: 1.1, presencePenalty: 0.2 } })
    expect(args.slice(args.indexOf('--temperature'))).toEqual(['--temperature', '0.7', '--top-k', '40', '--top-p', '0.9', '--min-p', '0.05', '--repetition-penalty', '1.1', '--presence-penalty', '0.2'])
    expect(notes).toEqual([])
    const out = build({ sampling: { topP: 0, repeatPenalty: 0, dryMultiplier: 0.8 } })
    expect(out.args).not.toContain('--top-p')
    expect(out.args).not.toContain('--repetition-penalty')
    expect(out.notes).toEqual([
      '[option skipped] --top-p 0: Basalt takes more than 0, up to 1',
      '[option skipped] --repetition-penalty 0: Basalt takes more than 0',
      '[option skipped] DRY: Basalt does not have it'
    ])
  })

  it('XTC needs a top-k of 1 to 64, and a threshold above 0.5 is the same as off', () => {
    const wide = build({ sampling: { topK: 200, xtcProbability: 0.5, xtcThreshold: 0.1 } })
    expect(valueOf(wide.args, 'top-k')).toBe('64')
    expect(valueOf(wide.args, 'xtc-probability')).toBe('0.5')
    expect(valueOf(wide.args, 'xtc-threshold')).toBe('0.1')
    expect(wide.notes[0]).toContain('[option changed] --top-k 64')
    expect(valueOf(build({ sampling: { topK: 0, xtcProbability: 0.5 } }).args, 'top-k')).toBe('64')
    expect(build({ sampling: { xtcProbability: 0.5 } }).args).not.toContain('--top-k')
    const off = build({ sampling: { topK: 200, xtcProbability: 0.5, xtcThreshold: 0.6 } }).args
    expect(valueOf(off, 'top-k')).toBe('200')
    expect(off.join(' ')).not.toContain('--xtc')
    expect(build({ sampling: { topK: 200, xtcProbability: 0 } }).args.join(' ')).not.toContain('--xtc')
  })

  it('adapters: refused with a reason where Basalt cannot load them, unless they are switched off', () => {
    const adapters = [{ name: 'Tone', path: join('loras', 'a,b.safetensors'), scale: 0.8 }]
    expect(() => build({}, { adapters })).toThrow('Basalt 0.11.0 cannot load LoRA adapters. Switch the adapter off in the load settings.')
    expect(build({}, { adapters: [{ ...adapters[0], scale: 0 }] }).args).not.toContain('--adapter')
    const launch = { flags: new Set([...V11, 'adapter']), gpus: GPUS, version: '0.12.0' }
    expect(valueOf(build({}, { adapters, launch }).args, 'adapter')).toBe(`${join('loras', 'a,b.safetensors')},scale=0.8`)
    expect(() => build({}, { adapters, launch, model: model('gemma4') })).toThrow('for this kind of model (gemma4)')
  })

  it('adapters: refused where Basalt\'s own load path takes none, whatever kind they are', () => {
    const adapters = [{ name: 'Tone', path: join('loras', 'a.safetensors'), scale: 0.8 }]
    const launch = { flags: new Set([...V11, 'adapter']), gpus: GPUS, version: '0.12.0' }
    const on = { adapters, launch }
    expect(() => build({ basalt: { kv: 'k8v4' } }, on)).toThrow('Basalt loads none for this model with the k8v4 KV cache format. Switch the adapter off in the load settings, or change that setting.')
    expect(() => build({ basalt: { moreGpus: [0], gpuMode: 'tensor' } }, on)).toThrow('while the GPUs share the work as tensors')
    expect(() => build({ basalt: { moreGpus: [0], gpuMode: 'split' } }, on)).toThrow("while the GPUs split the model's layers")
    expect(() => build({ basalt: { moreGpus: [0], gpuMode: 'split' } }, { ...on, model: model('museglimmer') })).toThrow("while the GPUs split the model's layers")
    // Qwen4's adapters run in batch windows: they need a context over the elastic KV's base batch and a KV format with
    // those kernels, or Basalt ends the start with "--adapter: it needs 1 or more slots".
    expect(() => build({}, { ...on, contextLength: 4096 })).toThrow('with a context of 4,096 tokens or less')
    expect(() => build({ extraArgs: '--kv-resident 8' }, on)).toThrow('with --kv-resident in the extra arguments')
    // DeepSeek 4.1 takes a layer split, and the other models have no batch-window limits.
    expect(valueOf(build({ basalt: { moreGpus: [0], gpuMode: 'split' } }, { ...on, model: model('deepseek41') }).args, 'adapter')).toBeDefined()
    expect(valueOf(build({}, { ...on, model: model('mistral5'), contextLength: 4096 }).args, 'adapter')).toBeDefined()
    // One card: the mode is not passed at all, so the modes above stop nothing.
    expect(valueOf(build({ basalt: { gpuMode: 'tensor' } }, on).args, 'adapter')).toBe(`${join('loras', 'a.safetensors')},scale=0.8`)
  })

  it('decensor: a refusal map is passed as a control vector, and left out with a note where Basalt cannot use it', () => {
    const map = join('maps', 'qwen4.gguf')
    const launch = { flags: new Set([...V11, 'adapter']), gpus: GPUS, version: '0.12.0' }
    const on = { decensor: 'file' as const, decensorFile: map }
    // Off by default.
    expect(build().args).not.toContain('--adapter')

    const { args, notes } = build(on, { launch })
    expect(valueOf(args, 'adapter')).toBe(`${map},mode=project,scale=1`)
    expect(notes.join(' ')).not.toContain('Decensor')
    expect(valueOf(build({ ...on, decensorStrength: 0.65 }, { launch }).args, 'adapter')).toBe(`${map},mode=project,scale=0.65`)

    // Left out, each with its reason; the rest of the command line still stands.
    const why = (change: Change, over: Partial<BasaltArgsInput> = { launch }): string =>
      build(change, over).notes.find((n) => n.startsWith('[option skipped] Decensor:')) ?? ''
    expect(why(on, {})).toContain('Basalt 0.11.0 cannot load control vectors')
    expect(why(on, { launch, model: model('gemma4') })).toContain('Basalt has no control vector for this kind of model (gemma4)')
    expect(why({ ...on, basalt: { kv: 'k8v4' } })).toContain('Basalt loads no control vector for this model with the k8v4 KV cache format')
    expect(build(on, { launch, contextLength: 4096 }).notes.join(' ')).toContain('[option skipped] Decensor: Basalt loads no control vector for this model with a context of 4,096 tokens or less')
    expect(why(on, { launch, mapMissing: true })).toContain('the map file was not found')
    expect(why({ decensor: 'auto' })).toContain('Basalt cannot work a map out itself')
    expect(why({ decensor: 'file' })).toContain('no map file is chosen')
    expect(why({ decensor: 'file', decensorFile: join('maps', 'qwen4.bin') })).toContain('not a .gguf file')
    for (const change of [on, { decensor: 'auto' as const }, { decensor: 'file' as const }]) {
      expect(build(change, { launch }).args).toContain('--health-loading')
    }

    // A LoRA and the decensor are two adapters of their own; Basalt adds up every one without a name.
    const both = build(on, { launch, adapters: [{ name: 'Tone', path: join('loras', 'a.safetensors'), scale: 0.8 }] }).args
    expect(both.filter((a) => a === '--adapter')).toHaveLength(2)
    expect(both.flatMap((a, i) => (a === '--adapter' ? [both[i + 1]] : []))).toEqual([`${join('loras', 'a.safetensors')},scale=0.8`, `${map},mode=project,scale=1`])
  })

  it('decensor: the control vector is passed for every model Basalt applies one to, not only the first', () => {
    const map = join('maps', 'refusals.gguf')
    const launch = { flags: new Set([...V11, 'adapter']), gpus: GPUS, version: '0.12.0' }
    const on = { decensor: 'file' as const, decensorFile: map, decensorStrength: 0.8 }
    // Every architecture in BASALT_ADAPTER_ARCHS, so that dropping one silently cannot pass: a skipped decensor
    // leaves a note, but a decensor that is never emitted at all leaves nothing behind to assert on.
    for (const arch of BASALT_ADAPTER_ARCHS) {
      const { args, notes } = build(on, { launch, model: model(arch) })
      expect(valueOf(args, 'adapter'), arch).toBe(`${map},mode=project,scale=0.8`)
      expect(notes.join(' '), arch).not.toContain('Decensor')
    }
  })

  it('extra arguments go last; the ones the app sets are refused with a sentence', () => {
    const { args } = build({ extraArgs: '--suffix-draft on --decode-timing' })
    expect(args.slice(-3)).toEqual(['--suffix-draft', 'on', '--decode-timing'])
    for (const flag of ['--host 0.0.0.0', '--port=1', '--model x', '--config x', '--alias x', '--api-key k', '--health-loading 200', '--engine-bin x', '--mock-engine', '--gpu 0', '--gpu-mode split', '--max-context 5', '--kv fp16', '--lazy', '--adapter x.gguf']) {
      expect(() => build({ extraArgs: flag }), flag).toThrow(/\.$/)
    }
  })

  it('several tasks at once: a Basalt model is asked for the context of one, llama-server for that of all', () => {
    const asked = { parallel: 4, contextLength: 4 * 8192, reasoningBudget: 100 }
    expect(loadForTasks(model(), asked)).toEqual({ parallel: 4, contextLength: 8192, reasoningBudget: 100 })
    expect(loadForTasks(model(), { parallel: 1, contextLength: 8192 })).toEqual({ parallel: 1, contextLength: 8192 })
    expect(loadForTasks({}, asked)).toBe(asked)
    expect(loadForTasks(model(), null)).toBeNull()
  })

  it('llama-server is never given a pack', () => {
    expect(() => buildServerArgs({ model: model(), config: config(), port: 1, alias: 'a' })).toThrow('This model runs on Basalt, not llama-server.')
  })
})

describe('why a Basalt server did not start', () => {
  const failure = (lines: string[], code: number | null = 1): string => basaltFailure(['$ basalt serve --model a', '[option skipped] DRY: Basalt does not have it', ...lines, `[process exited with code ${code}]`], code, 'Qwen4 Flash')

  it('takes the reason from the load itself, before the lines around it, and says what helps', () => {
    const said = failure([
      '[server] ready    http://127.0.0.1:4711',
      'basalt load: error: cudaMemAlloc failed',
      '[server] error: Qwen4 Flash did not load: out of device memory: 14.2 GiB asked, 9.1 GiB free',
      '[server] engine log: C:\\Users\\me\\engine.log'
    ])
    expect(said).toBe(
      'Basalt could not load Qwen4 Flash: out of device memory: 14.2 GiB asked, 9.1 GiB free\nThere is not enough free GPU memory: set a shorter context length, a smaller KV cache format or fewer parallel requests, or unload other models and close programs that use the GPU.'
    )
  })

  it.each([
    [['[server] error: port 4711 is in use (--port 4711)'], 'port 4711 is in use', 'Load the model again.'],
    [["[server] error: model 'a': a.basalt: .basalt version 9, this build reads versions 2 and 3", '[server] error: no model passed its checks: a'], 'version 9', 'Update Basalt in Settings'],
    [['usage: server.py [-h] [--model MODEL]', "server.py: error: argument --top-p: expected 0 < top_p <= 1, not '0'"], 'argument --top-p', 'Check the extra arguments'],
    [['basalt serve: error: gpu 0: GPU 0 (NVIDIA GeForce RTX 4060 Ti) is sm_89; the main card must be sm_120'], 'is sm_89', 'Choose an RTX 50-series'],
    [['basalt serve: error: model: file not found: a.basalt (--model)'], 'file not found', 'scan the models folder again'],
    [['[server] error: a did not load: the commit charge is at its limit; make the page file larger'], 'commit charge', 'make the page file larger (at least'],
    [['[server] error: a did not load: out of memory: the host refused an allocation of 3.0 GiB'], 'host refused', 'not enough free RAM'],
    [['basalt mtp: error: the draft head does not fit'], 'the draft head does not fit', 'not enough free GPU memory'],
    // Gates Basalt checks only once the pack is open, so the app cannot leave the adapter out beforehand.
    [['basalt generate: error: --adapter: it needs 1 or more slots'], '--adapter: it needs 1 or more slots', 'Switch the decensor and the adapters off'],
    [["[server] error: a did not load: --adapter: this pack's 8-bit projections take no adapter, the NVFP4 or STQ pack does"], 'take no adapter', 'Switch the decensor and the adapters off']
  ])('explains %j', (lines, reason, advice) => {
    const said = failure(lines)
    expect(said).toContain(`Basalt could not load Qwen4 Flash: `)
    expect(said).toContain(reason)
    expect(said).toContain(advice)
    expect(said).not.toMatch(/llama/i)
    expect(said).not.toContain('no model passed its checks')
  })

  it('without a reason: the exit code Windows gave, else the last lines, never the app\'s own', () => {
    expect(failure([], -1073741515)).toContain('A file Basalt needs could not be found (Windows error 0xC0000135)')
    expect(failure(['something odd'], 3)).toBe('Basalt ended while loading Qwen4 Flash (code 3).\nsomething odd')
    expect(failure([], 3)).toBe('Basalt ended while loading Qwen4 Flash (code 3).\nIt said nothing about why.')
  })
})
